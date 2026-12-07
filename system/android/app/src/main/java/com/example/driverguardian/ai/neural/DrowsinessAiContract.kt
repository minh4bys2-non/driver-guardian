package com.example.driverguardian.ai.neural

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.Closeable
import java.io.FileNotFoundException

/**
 * Black-box AI model metadata decoupled from Android UI/session code so AI engineers
 * can drop in a new compatible model version without rewriting the Android pipeline.
 */
data class AiModelMetadata(
    val modelVariant: String,
    val modelVersion: String,
    val expectedSha256: String,
    val actualSha256: String? = null,
    val executionProvider: String = "CPUExecutionProvider",
)

enum class AiModelHealthStatus {
    NOT_INITIALIZED,
    LOADING,
    READY,
    TIMEOUT,
    UNAVAILABLE,
    ERROR,
}

data class AiModelHealthSnapshot(
    val status: AiModelHealthStatus = AiModelHealthStatus.NOT_INITIALIZED,
    val metadata: AiModelMetadata,
    val lastLatencyMs: Double? = null,
    val lastErrorMessage: String? = null,
)

fun interface AiModelLoader<T : Closeable> {
    fun load(): T
}

fun interface AiInputAdapter<RawIn, ModelIn> {
    fun adaptInput(raw: RawIn): ModelIn
}

fun interface AiOutputAdapter<ModelOut, DomainOut> {
    fun adaptOutput(output: ModelOut): DomainOut
}

/**
 * Pluggable black-box inference engine contract for Driver Guardian.
 */
interface DrowsinessInferenceEngine : NeuralClassifier {
    val health: StateFlow<AiModelHealthSnapshot>
    val inferenceTimeoutMs: Long
}

/**
 * Default ONNX FP32 black-box engine wrapping [OnnxNeuralClassifier] with explicit
 * health status tracking, timeout warning/detection, and safe resource cleanup.
 */
class OnnxDrowsinessInferenceEngine(
    private val loader: AiModelLoader<OnnxNeuralClassifier>,
    private val config: NeuralBranchConfig = NeuralBranchConfig.DEFAULT,
    override val inferenceTimeoutMs: Long = DEFAULT_INFERENCE_TIMEOUT_MS,
) : DrowsinessInferenceEngine {

    private val lock = Any()
    @Volatile private var delegate: OnnxNeuralClassifier? = null
    @Volatile private var closed: Boolean = false

    private val _health = MutableStateFlow(
        AiModelHealthSnapshot(
            status = AiModelHealthStatus.NOT_INITIALIZED,
            metadata = AiModelMetadata(
                modelVariant = config.primaryModelAssetPath,
                modelVersion = config.modelVersion,
                expectedSha256 = config.expectedModelSha256,
                executionProvider = if (config.enableXnnpack) "XNNPACK+CPU" else "CPUExecutionProvider",
            ),
        ),
    )
    override val health: StateFlow<AiModelHealthSnapshot> = _health.asStateFlow()

    override val modelVariant: String
        get() = delegate?.modelVariant ?: config.primaryModelAssetPath

    override val cachedFrameCount: Int
        get() = delegate?.cachedFrameCount ?: 0

    fun initialize(): Boolean {
        if (closed) return false
        delegate?.let { return true }
        synchronized(lock) {
            if (closed) return false
            delegate?.let { return true }
            _health.value = _health.value.copy(status = AiModelHealthStatus.LOADING, lastErrorMessage = null)
            return try {
                val loaded = loader.load()
                if (closed) {
                    runCatching { loaded.close() }
                    return false
                }
                delegate = loaded
                _health.value = AiModelHealthSnapshot(
                    status = AiModelHealthStatus.READY,
                    metadata = _health.value.metadata.copy(
                        modelVariant = loaded.modelVariant,
                        actualSha256 = loaded.modelSha256,
                    ),
                )
                true
            } catch (error: Throwable) {
                val isMissing = error is FileNotFoundException || error.cause is FileNotFoundException
                _health.value = _health.value.copy(
                    status = if (isMissing) AiModelHealthStatus.UNAVAILABLE else AiModelHealthStatus.ERROR,
                    lastErrorMessage = error.message ?: error.javaClass.simpleName,
                )
                false
            }
        }
    }

    override fun predictAndUpdateCache(snapshot: NeuralWindowSnapshot): OnnxPredictionResult {
        val active = delegate ?: return OnnxPredictionResult(
            probDrowsy = null,
            tNewFrames = 0,
            tOldFrames = 0,
            cachedFrameCount = 0,
            latencyMs = 0.0,
            modelVariant = modelVariant,
            errorMessage = _health.value.lastErrorMessage ?: "Model not initialized",
        )
        val result = active.predictAndUpdateCache(snapshot)
        val nextStatus = when {
            result.errorMessage != null -> AiModelHealthStatus.ERROR
            result.latencyMs > inferenceTimeoutMs -> AiModelHealthStatus.TIMEOUT
            else -> AiModelHealthStatus.READY
        }
        _health.value = _health.value.copy(
            status = nextStatus,
            lastLatencyMs = result.latencyMs,
            lastErrorMessage = result.errorMessage ?: if (nextStatus == AiModelHealthStatus.TIMEOUT) {
                "Inference exceeded timeout budget (${result.latencyMs.toLong()}ms > ${inferenceTimeoutMs}ms)"
            } else {
                null
            },
        )
        return result
    }

    override fun resetCache() {
        delegate?.resetCache()
    }

    override fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
            runCatching { delegate?.close() }
            delegate = null
            _health.value = _health.value.copy(status = AiModelHealthStatus.NOT_INITIALIZED)
        }
    }

    companion object {
        const val DEFAULT_INFERENCE_TIMEOUT_MS = 1_500L

        fun fromAssets(
            context: Context,
            config: NeuralBranchConfig = NeuralBranchConfig.DEFAULT,
            inferenceTimeoutMs: Long = DEFAULT_INFERENCE_TIMEOUT_MS,
        ): OnnxDrowsinessInferenceEngine = OnnxDrowsinessInferenceEngine(
            loader = AiModelLoader { OnnxNeuralClassifier.createFromAssets(context, config) },
            config = config,
            inferenceTimeoutMs = inferenceTimeoutMs,
        )
    }
}
