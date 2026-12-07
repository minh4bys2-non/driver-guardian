package com.example.driverguardian.ai.neural

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import com.example.driverguardian.ai.monitoring.ThreadDebugLogger
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest
import kotlin.math.min

/**
 * Kết quả một lần suy luận gia tăng của `OnnxNeuralClassifier` trên Luồng 2 & Luồng 3.
 */
data class OnnxPredictionResult(
    val probDrowsy: Double?,
    val tNewFrames: Int,
    val tOldFrames: Int,
    val cachedFrameCount: Int,
    val latencyMs: Double,
    val modelVariant: String,
    val errorMessage: String? = null,
) {
    val drowsyScore: Double? get() = probDrowsy
    val cachedP4Count: Int get() = cachedFrameCount
    val deltaFramesProcessed: Int get() = tNewFrames
    val inferenceMs: Double get() = latencyMs
}

/**
 * Giao diện trừu tượng cho bộ phân loại mạng học sâu để dễ dàng kiểm thử đơn vị (Unit Test)
 * mà không cần phụ thuộc phần cứng Android khi chạy mock.
 */
interface NeuralClassifier : Closeable {
    val modelVariant: String
    val activeModelVariant: String get() = modelVariant
    val cachedFrameCount: Int
    fun predictAndUpdateCache(snapshot: NeuralWindowSnapshot): OnnxPredictionResult
    fun resetCache()
}

/**
 * Bộ phân loại học sâu `ExportDrowsyClassifier` (`CNN–ConvGRU`) trên ONNX Runtime
 * được tối ưu hóa cho tập lệnh `ARMv8.0-A` của Qualcomm Snapdragon 680 (Đặc tả Mục 5.3):
 * - Giới hạn `setIntraOpNumThreads(2)` và `allow_spinning = "0"` để chừa 2 nhân lớn Kryo 265 Gold cho Camera & UI.
 * - Tích hợp XNNPACK.
 * - Duy trì bộ đệm đặc trưng `cachedP4` (`p4_old` kích thước `[T_old, 128, 14, 14]`, tối đa 50 frames = 4.79 MB)
 *   để giảm 63.8% khối lượng tính toán mỗi giây.
 */
class OnnxNeuralClassifier(
    modelBytes: ByteArray,
    override val modelVariant: String = NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH,
    val config: NeuralBranchConfig = NeuralBranchConfig.DEFAULT
) : NeuralClassifier {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val modelSha256: String

    // Bộ đệm đặc trưng P4 (tối đa 50 x 25,088 floats = 4.79 MB) thuộc quyền sở hữu độc quyền của Luồng 2
    private var cachedP4: FloatArray = FloatArray(config.neuralCount * config.p4ElementsPerFrame)
    override var cachedFrameCount: Int = 0
        private set
    var cachedGeneration: Long = -1L
        private set
    var cachedSeqId: Long = -1L
        private set
    var lastProbDrowsy: Double? = null
        private set
    private var closed: Boolean = false

    init {
        modelSha256 = sha256(modelBytes)
        require(modelSha256.equals(config.expectedModelSha256, ignoreCase = true)) {
            "ONNX checksum mismatch for $modelVariant: expected=${config.expectedModelSha256}, actual=$modelSha256"
        }
        session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(config.intraOpNumThreads)
            options.setInterOpNumThreads(config.interOpNumThreads)
            options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
            options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            runCatching {
                options.addConfigEntry(config.allowSpinningConfigKey, config.allowSpinningConfigValue)
            }
            if (config.enableXnnpack) {
                try {
                    options.addXnnpack(mapOf(config.xnnpackThreadsKey to config.intraOpNumThreads.toString()))
                } catch (_: Throwable) {
                    // Fallback an toàn về CPU chuẩn nếu bản build ORT không kèm XNNPACK
                }
            }
            env.createSession(modelBytes, options)
        }
        try {
            validateModelContract()
        } catch (error: Throwable) {
            session.close()
            throw IllegalArgumentException(
                "Invalid ONNX contract for $modelVariant (${config.modelVersion}): ${error.message}",
                error,
            )
        }
        ThreadDebugLogger.infoOnnxPool(
            "OrtSession initialized: model=$modelVariant, version=${config.modelVersion}, sha256=$modelSha256, " +
                "intraOpThreads=${config.intraOpNumThreads}, " +
                "interOpThreads=${config.interOpNumThreads}, allow_spinning=${config.allowSpinningConfigValue}, xnnpack=${config.enableXnnpack}"
        )
    }

    @Synchronized
    override fun resetCache() {
        check(!closed) { "ONNX classifier is closed" }
        cachedFrameCount = 0
        cachedGeneration = -1L
        cachedSeqId = -1L
        lastProbDrowsy = null
    }

    /**
     * Thực thi suy luận cửa sổ trượt gia tăng và cập nhật cache `p4_old`.
     * Chạy độc quyền trên Luồng 2 (`HeavyComputeWorker`) và sử dụng Luồng 3 (`2 Intra-Op Threads`).
     */
    @Synchronized
    override fun predictAndUpdateCache(snapshot: NeuralWindowSnapshot): OnnxPredictionResult {
        check(!closed) { "ONNX classifier is closed" }
        val startedNs = nowNs()

        val delta = snapshot.getNewFramesSince(cachedGeneration, cachedSeqId, cachedFrameCount)
        if (delta.newChwFrames.isEmpty()) {
            return OnnxPredictionResult(
                probDrowsy = lastProbDrowsy,
                tNewFrames = 0,
                tOldFrames = cachedFrameCount,
                cachedFrameCount = cachedFrameCount,
                latencyMs = 0.0,
                modelVariant = modelVariant
            )
        }

        val tNew = delta.newChwFrames.size
        val tOld = delta.keepOldCount
        return try {
            runInference(delta, tNew, tOld, startedNs)
        } catch (error: Throwable) {
            val message = "ONNX inference failed for $modelVariant: ${error.message ?: error.javaClass.simpleName}"
            ThreadDebugLogger.logOnnxPool(message)
            OnnxPredictionResult(
                probDrowsy = null,
                tNewFrames = tNew,
                tOldFrames = tOld,
                cachedFrameCount = cachedFrameCount,
                latencyMs = (nowNs() - startedNs) / 1_000_000.0,
                modelVariant = modelVariant,
                errorMessage = message,
            )
        }
    }

    private fun runInference(
        delta: NeuralDeltaBatch,
        tNew: Int,
        tOld: Int,
        startedNs: Long,
    ): OnnxPredictionResult {
        val chwBytes = config.chwBytesPerFrame
        val p4Elements = config.p4ElementsPerFrame

        // 1. Đóng gói tensor "video": uint8 [T_new, 3, 224, 224]
        val videoByteBuffer = ByteBuffer.allocateDirect(tNew * chwBytes).order(ByteOrder.nativeOrder())
        for (frameBytes in delta.newChwFrames) {
            require(frameBytes.size == chwBytes) {
                "Invalid CHW frame size: expected=$chwBytes, actual=${frameBytes.size}"
            }
            videoByteBuffer.put(frameBytes, 0, chwBytes)
        }
        videoByteBuffer.rewind()
        val videoShape = longArrayOf(
            tNew.toLong(),
            config.channelsRgb.toLong(),
            config.imageSize.toLong(),
            config.imageSize.toLong()
        )

        // 2. Đóng gói tensor "p4_old": float32 [T_old, 128, 14, 14]
        val oldElements = tOld * p4Elements
        val p4OldBuffer = FloatBuffer.allocate(oldElements)
        if (tOld > 0) {
            val startOffset = (cachedFrameCount - tOld) * p4Elements
            p4OldBuffer.put(cachedP4, startOffset, oldElements)
        }
        p4OldBuffer.rewind()
        val p4OldShape = longArrayOf(
            tOld.toLong(),
            config.p4Channels.toLong(),
            config.p4Height.toLong(),
            config.p4Width.toLong()
        )

        OnnxTensor.createTensor(env, videoByteBuffer, videoShape, OnnxJavaType.UINT8).use { videoTensor ->
            OnnxTensor.createTensor(env, p4OldBuffer, p4OldShape).use { p4OldTensor ->
                val inputs = mapOf(
                    config.inputVideoTensorName to videoTensor,
                    config.inputP4OldTensorName to p4OldTensor
                )
                session.run(inputs).use { results ->
                    val probTensor = results.get(config.outputProbTensorName).orElseThrow {
                        IllegalStateException("Missing ONNX output '${config.outputProbTensorName}'")
                    } as? OnnxTensor ?: error("Output '${config.outputProbTensorName}' is not a tensor")
                    val p4OutTensor = results.get(config.outputP4FeaturesTensorName).orElseThrow {
                        IllegalStateException("Missing ONNX output '${config.outputP4FeaturesTensorName}'")
                    } as? OnnxTensor ?: error("Output '${config.outputP4FeaturesTensorName}' is not a tensor")

                    validateRuntimeOutput(
                        name = config.outputProbTensorName,
                        tensor = probTensor,
                        expectedShape = longArrayOf(1, NeuralBranchConfig.DEFAULT_CLASS_COUNT.toLong()),
                    )
                    validateRuntimeOutput(
                        name = config.outputP4FeaturesTensorName,
                        tensor = p4OutTensor,
                        expectedShape = longArrayOf(
                            (tOld + tNew).toLong(),
                            config.p4Channels.toLong(),
                            config.p4Height.toLong(),
                            config.p4Width.toLong(),
                        ),
                    )

                    val probFloatBuf = probTensor.floatBuffer
                    require(probFloatBuf.remaining() == NeuralBranchConfig.DEFAULT_CLASS_COUNT) {
                        "Invalid '${config.outputProbTensorName}' element count: ${probFloatBuf.remaining()}"
                    }
                    repeat(NeuralBranchConfig.DEFAULT_CLASS_COUNT) { index ->
                        require(probFloatBuf.get(index).isFinite()) {
                            "Non-finite '${config.outputProbTensorName}' value at index $index"
                        }
                    }
                    val probDrowsy = probFloatBuf.get(config.drowsyClassIndex).toDouble()

                    val p4OutBuf = p4OutTensor.floatBuffer
                    val totalOutFrames = tOld + tNew
                    val keepFrames = min(totalOutFrames, config.neuralCount)
                    val keepElements = keepFrames * p4Elements
                    val skipElements = (totalOutFrames - keepFrames) * p4Elements
                    require(p4OutBuf.remaining() == totalOutFrames * p4Elements) {
                        "Invalid '${config.outputP4FeaturesTensorName}' element count: " +
                            "expected=${totalOutFrames * p4Elements}, actual=${p4OutBuf.remaining()}"
                    }
                    val finiteCheck = p4OutBuf.duplicate().apply { position(skipElements) }
                    repeat(keepElements) { index ->
                        require(finiteCheck.get().isFinite()) {
                            "Non-finite '${config.outputP4FeaturesTensorName}' value at kept index $index"
                        }
                    }

                    if (cachedP4.size < keepElements) {
                        cachedP4 = FloatArray(config.neuralCount * p4Elements)
                    }
                    p4OutBuf.position(skipElements)
                    p4OutBuf.get(cachedP4, 0, keepElements)

                    cachedFrameCount = keepFrames
                    cachedGeneration = delta.generation
                    cachedSeqId = delta.latestSeqId
                    lastProbDrowsy = probDrowsy

                    val endedNs = nowNs()
                    val latencyMs = (endedNs - startedNs) / 1_000_000.0
                    ThreadDebugLogger.logOnnxPool(
                        String.format(
                            java.util.Locale.US,
                            "ONNX incremental run: T_new=%d, T_old=%d -> p4_cached=%d/%d, probDrowsy=%.4f, latencyMs=%.2fms (%s)",
                            tNew,
                            tOld,
                            cachedFrameCount,
                            config.neuralCount,
                            probDrowsy,
                            latencyMs,
                            modelVariant,
                        )
                    )

                    return OnnxPredictionResult(
                        probDrowsy = probDrowsy,
                        tNewFrames = tNew,
                        tOldFrames = tOld,
                        cachedFrameCount = cachedFrameCount,
                        latencyMs = latencyMs,
                        modelVariant = modelVariant
                    )
                }
            }
        }
    }

    private fun validateModelContract() {
        val expectedInputs = setOf(config.inputVideoTensorName, config.inputP4OldTensorName)
        val expectedOutputs = setOf(config.outputProbTensorName, config.outputP4FeaturesTensorName)
        require(session.inputInfo.keys == expectedInputs) {
            "Input names mismatch: expected=$expectedInputs, actual=${session.inputInfo.keys}"
        }
        require(session.outputInfo.keys == expectedOutputs) {
            "Output names mismatch: expected=$expectedOutputs, actual=${session.outputInfo.keys}"
        }
        validateTensorDefinition(
            role = "input",
            name = config.inputVideoTensorName,
            info = tensorInfo(session.inputInfo, config.inputVideoTensorName),
            expectedType = OnnxJavaType.UINT8,
            expectedFixedShape = longArrayOf(-1, config.channelsRgb.toLong(), config.imageSize.toLong(), config.imageSize.toLong()),
        )
        validateTensorDefinition(
            role = "input",
            name = config.inputP4OldTensorName,
            info = tensorInfo(session.inputInfo, config.inputP4OldTensorName),
            expectedType = OnnxJavaType.FLOAT,
            expectedFixedShape = longArrayOf(-1, config.p4Channels.toLong(), config.p4Height.toLong(), config.p4Width.toLong()),
        )
        validateTensorDefinition(
            role = "output",
            name = config.outputProbTensorName,
            info = tensorInfo(session.outputInfo, config.outputProbTensorName),
            expectedType = OnnxJavaType.FLOAT,
            expectedFixedShape = longArrayOf(-1, NeuralBranchConfig.DEFAULT_CLASS_COUNT.toLong()),
        )
        validateTensorDefinition(
            role = "output",
            name = config.outputP4FeaturesTensorName,
            info = tensorInfo(session.outputInfo, config.outputP4FeaturesTensorName),
            expectedType = OnnxJavaType.FLOAT,
            expectedFixedShape = longArrayOf(-1, config.p4Channels.toLong(), config.p4Height.toLong(), config.p4Width.toLong()),
        )
    }

    private fun tensorInfo(infoByName: Map<String, ai.onnxruntime.NodeInfo>, name: String): TensorInfo {
        val valueInfo = infoByName[name]?.info
            ?: error("Missing tensor definition '$name'")
        return valueInfo as? TensorInfo ?: error("'$name' is not a dense tensor")
    }

    private fun validateTensorDefinition(
        role: String,
        name: String,
        info: TensorInfo,
        expectedType: OnnxJavaType,
        expectedFixedShape: LongArray,
    ) {
        require(info.type == expectedType) {
            "$role '$name' dtype mismatch: expected=$expectedType, actual=${info.type}"
        }
        val actual = info.shape
        require(actual.size == expectedFixedShape.size) {
            "$role '$name' rank mismatch: expected=${expectedFixedShape.size}, actual=${actual.size}"
        }
        expectedFixedShape.indices.forEach { index ->
            val expected = expectedFixedShape[index]
            if (expected < 0) {
                require(actual[index] < 0 || actual[index] > 0) {
                    "$role '$name' dynamic dimension $index is invalid: ${actual[index]}"
                }
            } else {
                require(actual[index] == expected) {
                    "$role '$name' shape mismatch at dimension $index: expected=$expected, actual=${actual[index]}"
                }
            }
        }
    }

    private fun validateRuntimeOutput(name: String, tensor: OnnxTensor, expectedShape: LongArray) {
        val info = tensor.info
        require(info.type == OnnxJavaType.FLOAT) {
            "Runtime output '$name' dtype mismatch: expected=FLOAT, actual=${info.type}"
        }
        require(info.shape.contentEquals(expectedShape)) {
            "Runtime output '$name' shape mismatch: expected=${expectedShape.contentToString()}, " +
                "actual=${info.shape.contentToString()}"
        }
    }

    private fun nowNs(): Long = System.nanoTime()

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        runCatching { session.close() }
    }

    companion object {
        /**
         * Khởi tạo classifier FP32 từ root assets và bắt buộc khớp SHA-256 trong cấu hình.
         */
        fun createFromAssets(
            context: Context,
            config: NeuralBranchConfig = NeuralBranchConfig.DEFAULT
        ): OnnxNeuralClassifier {
            val assetPath = config.primaryModelAssetPath
            return try {
                val bytes = context.assets.open(assetPath).use { it.readBytes() }
                OnnxNeuralClassifier(
                    modelBytes = bytes,
                    modelVariant = assetPath,
                    config = config,
                )
            } catch (error: Throwable) {
                throw IllegalStateException(
                    "Failed to initialize FP32 ONNX model '$assetPath' " +
                        "(version=${config.modelVersion}, expectedSha256=${config.expectedModelSha256}): " +
                        (error.message ?: error.javaClass.simpleName),
                    error,
                )
            }
        }

        internal fun sha256(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256")
            .digest(bytes)
            .joinToString("") { "%02X".format(it) }
    }
}
