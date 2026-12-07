package com.example.driverguardian.ai.monitoring

import android.content.Context
import android.os.Process
import androidx.camera.core.Preview
import androidx.lifecycle.LifecycleOwner
import com.example.driverguardian.ai.monitoring.camera.CameraXFrameSource
import com.example.driverguardian.ai.monitoring.camera.FaceLandmarkerClient
import com.example.driverguardian.ai.monitoring.camera.FaceLandmarkerFrameResult
import com.example.driverguardian.ai.monitoring.camera.MediaPipeFaceLandmarkerClient
import com.example.driverguardian.ai.monitoring.camera.RgbaFramePacket
import com.example.driverguardian.ai.monitoring.model.MonitoringDiagnostics
import com.example.driverguardian.ai.monitoring.model.MonitoringRuntimeState
import com.example.driverguardian.ai.monitoring.model.MonitoringSnapshot
import com.example.driverguardian.ai.monitoring.model.NeuralRuntimeState
import com.example.driverguardian.ai.monitoring.time.CameraTimestampSource
import com.example.driverguardian.ai.neural.AiModelHealthSnapshot
import com.example.driverguardian.ai.neural.AiModelHealthStatus
import com.example.driverguardian.ai.neural.DrowsinessInferenceEngine
import com.example.driverguardian.ai.neural.NeuralBranchConfig
import com.example.driverguardian.ai.neural.NeuralClassifier
import com.example.driverguardian.ai.neural.OnnxDrowsinessInferenceEngine
import java.io.FileNotFoundException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

enum class CameraPermissionState { UNKNOWN, GRANTED, DENIED, UNAVAILABLE }

interface MonitoringEngineControl : AutoCloseable {
    val snapshot: StateFlow<MonitoringSnapshot?>
    val runtimeState: StateFlow<MonitoringRuntimeState>
    val diagnostics: StateFlow<MonitoringDiagnostics>
    val balanceBrightnessEnabled: StateFlow<Boolean>
        get() = MutableStateFlow(MonitoringConfig.DEFAULT_BALANCE_BRIGHTNESS_ENABLED)
    fun startSession(sessionId: Int)
    fun updatePermission(permission: CameraPermissionState)
    fun attachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) = Unit
    fun detachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) = Unit
    fun setBalanceBrightness(enabled: Boolean) = Unit
    fun stopSession()
}

/**
 * Multi-threaded real-time monitoring engine implementing the Snapdragon 680 v2 architecture:
 * - Thread 1A (`CameraIngestThread`): CameraX RGBA_8888 ingest, Zero-GC pool, BrightnessBalancer.
 * - Thread 1B (`UnifiedPhysicalThread`): Conflated frame consumer, MediaPipe GPU FaceLandmarker,
 *   lazy 5.0 FPS `NeuralBuffer`, and 30-60 FPS `PhysicalBranchProcessor`.
 * - Thread 2 (`HeavyComputeWorker`): 1.0 Hz window evaluator (`LazyHeadMotionWindow.evaluateExactFft`,
 *   `PhysicalNormalizer`, `FitnessEvaluator`) & exclusive owner of `p4_old` cache.
 * - Thread 3 (`OnnxIntraOpPool`): 2 Intra-Op ONNX threads managed inside `OnnxNeuralClassifier`.
 */
class DriverMonitoringEngine(private val context: Context) : MonitoringEngineControl {
    private val coordinator = DriverMonitoringCoordinator(cameraTimestampSource = CameraTimestampSource.UNKNOWN)
    private val _balanceBrightnessEnabled = MutableStateFlow(MonitoringConfig.DEFAULT_BALANCE_BRIGHTNESS_ENABLED)

    private var cameraSource: CameraXFrameSource? = null
    private var faceLandmarker: FaceLandmarkerClient? = null
    @Volatile private var neuralClassifier: DrowsinessInferenceEngine? = null
    @Volatile private var onnxEngine: OnnxDrowsinessInferenceEngine? = null
    private val onnxLock = Any()
    private val isClosed = AtomicBoolean(false)
    private val sessionTokenCounter = AtomicLong(0L)
    private val activeSessionGeneration = AtomicLong(0L)
    private val failedLoadGeneration = AtomicLong(-1L)
    private var lifecycleOwner: LifecycleOwner? = null
    private var surfaceProvider: Preview.SurfaceProvider? = null
    private var permission = CameraPermissionState.UNKNOWN
    private var activeSessionId: Int? = null

    // Dedicated executors for Thread 1B and Thread 2
    private val physicalExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread({
            runCatching { Process.setThreadPriority(MonitoringConfig.THREAD_PRIORITY_1B_PHYSICAL) }
            runnable.run()
        }, MonitoringConfig.THREAD_NAME_1B_PHYSICAL)
    }
    private val heavyWorkerExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread({
            runCatching { Process.setThreadPriority(MonitoringConfig.THREAD_PRIORITY_2_HEAVY_WORKER) }
            runnable.run()
        }, MonitoringConfig.THREAD_NAME_2_HEAVY_WORKER)
    }

    private val physicalScope = CoroutineScope(SupervisorJob() + physicalExecutor.asCoroutineDispatcher())
    private val heavyWorkerScope = CoroutineScope(SupervisorJob() + heavyWorkerExecutor.asCoroutineDispatcher())

    private val frameChannel = Channel<RgbaFramePacket>(Channel.CONFLATED)
    private val heavyEvalChannel = Channel<HeavyEvaluationRequest>(Channel.CONFLATED)
    private val inFlightPacketRef = AtomicReference<RgbaFramePacket?>(null)
    private val isHeavyWorkerBusy = java.util.concurrent.atomic.AtomicBoolean(false)

    private var physicalConsumerJob: Job? = null
    private var heavyWorkerJob: Job? = null

    override val snapshot = coordinator.snapshot
    override val runtimeState = coordinator.runtimeState
    override val diagnostics = coordinator.diagnostics
    override val balanceBrightnessEnabled: StateFlow<Boolean> = _balanceBrightnessEnabled.asStateFlow()

    init {
        startBackgroundWorkers()
    }

    private fun startBackgroundWorkers() {
        // Thread 2 (`HeavyComputeWorker`): consumes 1Hz evaluation requests; ONNX is loaded lazily on startSession().
        heavyWorkerJob = heavyWorkerScope.launch {
            for (request in heavyEvalChannel) {
                if (isClosed.get()) break
                if (request.generation != activeSessionGeneration.get()) continue
                isHeavyWorkerBusy.set(true)
                try {
                    val classifier = ensureNeuralClassifierLoaded(expectedGeneration = request.generation)
                    if (request.generation == activeSessionGeneration.get()) {
                        coordinator.runHeavyEvaluation(request, classifier)
                        val health = classifier?.health?.value
                        if (health != null && request.generation == activeSessionGeneration.get()) {
                            val mapped = when (health.status) {
                                AiModelHealthStatus.NOT_INITIALIZED -> NeuralRuntimeState.NOT_INITIALIZED
                                AiModelHealthStatus.LOADING -> NeuralRuntimeState.LOADING
                                AiModelHealthStatus.READY -> NeuralRuntimeState.READY
                                AiModelHealthStatus.TIMEOUT -> NeuralRuntimeState.TIMEOUT
                                AiModelHealthStatus.UNAVAILABLE -> NeuralRuntimeState.UNAVAILABLE
                                AiModelHealthStatus.ERROR -> NeuralRuntimeState.ERROR
                            }
                            coordinator.reportNeuralState(
                                state = mapped,
                                generation = request.generation,
                                modelVariant = health.metadata.modelVariant,
                                errorMessage = health.lastErrorMessage,
                            )
                        }
                    }
                } catch (error: Throwable) {
                    ThreadDebugLogger.logHeavyWorker(
                        "Heavy evaluation failed: ${error.message ?: error.javaClass.simpleName}",
                    )
                } finally {
                    isHeavyWorkerBusy.set(false)
                }
            }
        }

        // Thread 1B (`UnifiedPhysicalThread`): consumes latest frame from Thread 1A
        physicalConsumerJob = physicalScope.launch {
            for (packet in frameChannel) {
                val detector = faceLandmarker
                if (detector != null && detector.isReadyForFrame()) {
                    inFlightPacketRef.set(packet)
                    detector.detectRgba(
                        rgbaBytes = packet.buffer,
                        width = packet.width,
                        height = packet.height,
                        rotationDegrees = packet.rotationDegrees,
                        cameraTimestampNs = packet.sensorTimestampNs,
                        receiptElapsedNs = packet.receiptElapsedNs,
                        generation = packet.generation,
                    )
                }
            }
        }
    }

    private fun ensureNeuralClassifierLoaded(expectedGeneration: Long? = null): DrowsinessInferenceEngine? {
        if (isClosed.get()) return null
        if (expectedGeneration != null && expectedGeneration != activeSessionGeneration.get()) return null
        if (expectedGeneration != null && failedLoadGeneration.get() == expectedGeneration) return null
        neuralClassifier?.let { existing ->
            val h = existing.health.value
            val mapped = when (h.status) {
                AiModelHealthStatus.TIMEOUT -> NeuralRuntimeState.TIMEOUT
                AiModelHealthStatus.ERROR -> NeuralRuntimeState.ERROR
                AiModelHealthStatus.UNAVAILABLE -> NeuralRuntimeState.UNAVAILABLE
                else -> NeuralRuntimeState.READY
            }
            coordinator.reportNeuralState(
                state = mapped,
                generation = expectedGeneration,
                modelVariant = existing.modelVariant,
                errorMessage = h.lastErrorMessage,
            )
            return existing
        }
        synchronized(onnxLock) {
            if (isClosed.get()) return null
            if (expectedGeneration != null && expectedGeneration != activeSessionGeneration.get()) return null
            if (expectedGeneration != null && failedLoadGeneration.get() == expectedGeneration) return null
            neuralClassifier?.let { existing ->
                return existing
            }
            coordinator.reportNeuralState(
                state = NeuralRuntimeState.LOADING,
                generation = expectedGeneration,
            )
            val engine = OnnxDrowsinessInferenceEngine.fromAssets(context, NeuralBranchConfig.DEFAULT)
            val ok = engine.initialize()
            val health = engine.health.value
            if (ok) {
                if (isClosed.get()) {
                    runCatching { engine.close() }
                    return null
                }
                onnxEngine = engine
                neuralClassifier = engine
                failedLoadGeneration.set(-1L)
                if (expectedGeneration == null || expectedGeneration == activeSessionGeneration.get()) {
                    coordinator.reportNeuralState(
                        state = NeuralRuntimeState.READY,
                        generation = expectedGeneration,
                        modelVariant = engine.modelVariant,
                    )
                }
                ThreadDebugLogger.infoHeavyWorker("ONNX black-box engine ready on Thread 2: variant=${engine.modelVariant}")
                return engine
            } else {
                runCatching { engine.close() }
                if (expectedGeneration != null) {
                    failedLoadGeneration.set(expectedGeneration)
                }
                val state = when (health.status) {
                    AiModelHealthStatus.UNAVAILABLE -> NeuralRuntimeState.UNAVAILABLE
                    AiModelHealthStatus.TIMEOUT -> NeuralRuntimeState.TIMEOUT
                    else -> NeuralRuntimeState.ERROR
                }
                val message = health.lastErrorMessage ?: "ONNX initialization failed"
                if (expectedGeneration == null || expectedGeneration == activeSessionGeneration.get()) {
                    coordinator.reportNeuralState(
                        state = state,
                        generation = expectedGeneration,
                        errorMessage = message,
                    )
                }
                ThreadDebugLogger.logHeavyWorker(
                    "ONNX black-box engine initialization failed ($state): $message",
                )
                return null
            }
        }
    }

    override fun setBalanceBrightness(enabled: Boolean) {
        _balanceBrightnessEnabled.value = enabled
        cameraSource?.setBalanceBrightness(enabled)
        coordinator.reportBalanceBrightness(enabled)
        ThreadDebugLogger.logUi("User toggled Balance Brightness -> enabled=$enabled")
    }

    override fun startSession(sessionId: Int) {
        if (isClosed.get()) return
        if (activeSessionId == sessionId) return
        if (activeSessionId != null) stopSession()
        activeSessionId = sessionId
        // Strictly monotonic token prevents stale callbacks colliding when restarting the same sessionId.
        val generation = sessionTokenCounter.incrementAndGet()
        activeSessionGeneration.set(generation)
        failedLoadGeneration.set(-1L)
        coordinator.startSession(generation)
        coordinator.reportBalanceBrightness(_balanceBrightnessEnabled.value)
        coordinator.updateCameraPermission(permission == CameraPermissionState.GRANTED)
        // Lazy-load ONNX on Thread 2 only when a monitoring session starts (never on MainActivity launch)
        heavyWorkerScope.launch {
            if (isClosed.get() || activeSessionGeneration.get() != generation) return@launch
            val classifier = ensureNeuralClassifierLoaded(expectedGeneration = generation)
            if (activeSessionGeneration.get() == generation) {
                classifier?.resetCache()
            }
        }
        bindCameraIfReady()
    }

    override fun updatePermission(permission: CameraPermissionState) {
        if (this.permission == permission) return
        this.permission = permission
        coordinator.updateCameraPermission(permission == CameraPermissionState.GRANTED)
        if (permission == CameraPermissionState.GRANTED) bindCameraIfReady() else cameraSource?.stop()
    }

    override fun attachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) {
        this.lifecycleOwner = lifecycleOwner
        this.surfaceProvider = surfaceProvider
        bindCameraIfReady()
    }

    override fun detachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) {
        // Disposal from an old composition must not detach a newer preview after recreation.
        if (this.lifecycleOwner !== lifecycleOwner || this.surfaceProvider !== surfaceProvider) return
        cameraSource?.stop()
        this.lifecycleOwner = null
        this.surfaceProvider = null
    }

    private fun bindCameraIfReady() {
        val sessionId = activeSessionId ?: return
        val generation = activeSessionGeneration.get()
        if (generation == 0L) return
        val owner = lifecycleOwner ?: return
        val surface = surfaceProvider ?: return
        if (permission != CameraPermissionState.GRANTED) return
        try {
            if (faceLandmarker == null) {
                val detector = MediaPipeFaceLandmarkerClient(
                    context = context,
                    onResult = ::handleFaceLandmarkerResultOnPhysicalThread,
                    onError = coordinator::reportCameraError,
                )
                faceLandmarker = detector
                coordinator.reportActiveDelegate(detector.activeDelegate.name)
            }
            if (cameraSource == null) {
                cameraSource = CameraXFrameSource(
                    context = context,
                    faceLandmarker = null, // Frame handoff goes via conflated `frameChannel` to Thread 1B
                    onFramePacket = { packet ->
                        frameChannel.trySend(packet)
                    },
                    onError = coordinator::reportCameraError,
                    onTimestampSource = coordinator::reportCameraTimestampSource,
                ).also { source ->
                    source.setBalanceBrightness(_balanceBrightnessEnabled.value)
                }
            }
            cameraSource!!.start(owner, surface, generation)
        } catch (error: Exception) {
            coordinator.reportCameraError(
                generation,
                error.message ?: "Monitoring camera initialization failed",
            )
        }
    }

    private fun handleFaceLandmarkerResultOnPhysicalThread(result: FaceLandmarkerFrameResult) {
        val packet = inFlightPacketRef.getAndSet(null)
        coordinator.onCameraResultWithRgba(
            landmarks = result.landmarks,
            rgbaBytes = packet?.buffer,
            rawWidth = packet?.width ?: result.width,
            rawHeight = packet?.height ?: result.height,
            rotationDegrees = packet?.rotationDegrees ?: 0,
            rotatedWidth = result.width,
            rotatedHeight = result.height,
            cameraTimestampNs = result.cameraTimestampNs,
            receiptElapsedNs = result.receiptElapsedNs,
            generation = result.generation,
            inferenceMs = result.inferenceMs,
            ingestLatencyMs = packet?.ingestLatencyMs,
            onHeavyEvaluationDue = { request ->
                if (!isHeavyWorkerBusy.get()) {
                    heavyEvalChannel.trySend(request)
                }
            },
        )
    }

    override fun stopSession() {
        if (activeSessionId == null) return
        activeSessionGeneration.set(0L)
        cameraSource?.stop()
        inFlightPacketRef.set(null)
        coordinator.stopSession()
        activeSessionId = null
    }

    override fun close() {
        if (!isClosed.compareAndSet(false, true)) return
        stopSession()
        physicalConsumerJob?.cancel()
        heavyWorkerJob?.cancel()
        frameChannel.close()
        heavyEvalChannel.close()
        cameraSource?.close()
        cameraSource = null
        faceLandmarker?.close()
        faceLandmarker = null
        synchronized(onnxLock) {
            runCatching { neuralClassifier?.close() }
            neuralClassifier = null
        }
        physicalScope.cancel()
        heavyWorkerScope.cancel()
        physicalExecutor.shutdownNow()
        heavyWorkerExecutor.shutdownNow()
    }
}
