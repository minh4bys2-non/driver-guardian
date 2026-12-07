package com.example.driverguardian.ai.neural

import com.example.driverguardian.ai.fusion.FusionConfig
import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.ai.fusion.WindowEvaluationEngine
import com.example.driverguardian.ai.physical.model.PhysicalMetrics
import com.example.driverguardian.ai.physical.temporal.PitchSamplesSnapshot
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.sin

class OnnxNeuralClassifierTest {

    private val testConfig = NeuralBranchConfig(
        enableXnnpack = false,
        intraOpNumThreads = 2,
        interOpNumThreads = 1,
    )

    @Test
    fun `FP32 model initializes with verified contract and supports empty then streaming cache`() {
        val bytes = modelFile().readBytes()
        assertEquals(NeuralBranchConfig.DEFAULT_MODEL_SHA256, OnnxNeuralClassifier.sha256(bytes))

        OnnxNeuralClassifier(bytes, config = testConfig).use { classifier ->
            val darkFrames = List(5) { ByteArray(testConfig.chwBytesPerFrame) { 0 } }
            val first = classifier.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 5L, frames = darkFrames),
            )
            assertNull(first.errorMessage)
            assertEquals(0, first.tOldFrames)
            assertEquals(5, first.tNewFrames)
            assertEquals(5, first.cachedFrameCount)
            assertTrue(first.probDrowsy!!.isFinite())

            val brightFrames = List(5) { ByteArray(testConfig.chwBytesPerFrame) { 255.toByte() } }
            val second = classifier.predictAndUpdateCache(
                NeuralWindowSnapshot(
                    generation = 1L,
                    latestSeqId = 10L,
                    frames = darkFrames + brightFrames,
                ),
            )
            assertNull(second.errorMessage)
            assertEquals(5, second.tOldFrames)
            assertEquals(5, second.tNewFrames)
            assertEquals(10, second.cachedFrameCount)
            assertTrue(second.probDrowsy!!.isFinite())
            assertNotEquals(first.probDrowsy!!, second.probDrowsy!!, 1e-7)
            println(
                "ONNX_JVM_STREAMING firstLatencyMs=${first.latencyMs} " +
                    "streamingLatencyMs=${second.latencyMs} firstScore=${first.probDrowsy} " +
                    "streamingScore=${second.probDrowsy}",
            )
        }
    }

    @Test
    fun `real FP32 neural score reaches fusion without changing physical formulas`() {
        OnnxNeuralClassifier(modelFile().readBytes(), config = testConfig).use { classifier ->
            val frames = List(50) { frameIndex ->
                ByteArray(testConfig.chwBytesPerFrame) { byteIndex ->
                    ((frameIndex * 17 + byteIndex * 13) and 0xFF).toByte()
                }
            }
            val fps = 30.0
            val sampleCount = 1801
            val times = DoubleArray(sampleCount) { it / fps }
            val pitch = DoubleArray(sampleCount) { 4.0 * sin(2.0 * PI * times[it]) }
            val physical = validPhysicalMetrics()

            val evaluation = WindowEvaluationEngine().evaluateWindow(
                nowSec = 61.0,
                elapsedSec = 61.0,
                physicalMetrics = physical,
                blinkDurationsMs = doubleArrayOf(150.0, 200.0, 300.0),
                nodDurationsMs = doubleArrayOf(1200.0),
                pitchSnapshot = PitchSamplesSnapshot(
                    times = times,
                    values = pitch,
                    timestamp = 60.0,
                    windowSec = 60.0,
                    minAmplitudeDeg = 2.0,
                ),
                neuralSnapshot = NeuralWindowSnapshot(
                    generation = 1L,
                    latestSeqId = 50L,
                    frames = frames,
                ),
                neuralClassifier = classifier,
            )

            assertTrue(evaluation.status == PipelineStatus.ALERT || evaluation.status == PipelineStatus.DROWSY)
            assertTrue(evaluation.latestNeuralScore!!.isFinite())
            assertEquals(
                evaluation.latestNeuralScore,
                evaluation.rawFeatures!![FusionConfig.FEATURE_NEURALNETWORK_SCORE],
            )
            assertTrue(evaluation.cachedP4Count == 50)
            assertTrue(evaluation.fusionSummary != null)
            println(
                "ONNX_JVM_FUSION latencyMs=${evaluation.onnxInferenceMs} " +
                    "neuralScore=${evaluation.latestNeuralScore} status=${evaluation.status} " +
                    "fusionScore=${evaluation.fusionSummary!!.primaryScore}",
            )
        }
    }

    @Test
    fun `wrong tensor name fails initialization with explicit contract error`() {
        val error = runCatching {
            OnnxNeuralClassifier(
                modelBytes = modelFile().readBytes(),
                config = testConfig.copy(inputVideoTensorName = "wrong_video"),
            )
        }.exceptionOrNull()

        assertTrue(error is IllegalArgumentException)
        assertTrue(error!!.message!!.contains("Input names mismatch"))
    }

    @Test
    fun `wrong checksum is rejected before session use`() {
        val error = runCatching {
            OnnxNeuralClassifier(
                modelBytes = modelFile().readBytes(),
                config = testConfig.copy(expectedModelSha256 = "0".repeat(64)),
            )
        }.exceptionOrNull()

        assertTrue(error is IllegalArgumentException)
        assertTrue(error!!.message!!.contains("checksum mismatch"))
    }

    @Test
    fun `invalid CHW frame reports inference error without corrupting cache`() {
        OnnxNeuralClassifier(modelFile().readBytes(), config = testConfig).use { classifier ->
            val result = classifier.predictAndUpdateCache(
                NeuralWindowSnapshot(
                    generation = 1L,
                    latestSeqId = 1L,
                    frames = listOf(ByteArray(7)),
                ),
            )

            assertNull(result.probDrowsy)
            assertFalse(result.errorMessage.isNullOrBlank())
            assertTrue(result.errorMessage!!.contains("Invalid CHW frame size"))
            assertEquals(0, result.cachedFrameCount)
        }
    }

    private fun modelFile(): File {
        val candidates = listOf(
            File("src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("app/src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("src/debug/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("app/src/debug/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
        )
        return candidates.firstOrNull(File::isFile)
            ?: error("Missing ONNX asset; checked ${candidates.map(File::getAbsolutePath)}")
    }

    private fun validPhysicalMetrics(): PhysicalMetrics = PhysicalMetrics(
        timestampSec = 61.0,
        faceDetected = true,
        eyeReady = true,
        mouthReady = true,
        headReady = true,
        headCalibrated = true,
        poseValid = true,
        ear = 0.22,
        eyeState = 0,
        perclosPct = 20.0,
        p80EarThreshold = 0.25,
        blinkRatePerMin = 15.0,
        blinkDetected = false,
        eyeClosureDurationMs = 0.0,
        eyeObservedSec = 55.0,
        blinkCount = 15,
        blinkDurationMs = 200.0,
        mar = 0.15,
        mouthState = 0,
        pomPct = 5.0,
        yawnDetected = false,
        yawningFrequencyPerMin = 2.0,
        mouthOpenDurationMs = 0.0,
        mouthObservedSec = 55.0,
        yawnCount = 2,
        yawnDurationMs = 4500.0,
        pitchDeg = 1.0,
        yawDeg = 0.5,
        rollDeg = -0.5,
        overAngle = false,
        overAnglePct = 2.0,
        nodding = false,
        nodDetected = false,
        nodDurationMs = 0.0,
        noddingFrequencyPerMin = 1.0,
        headObservedSec = 55.0,
        nodCount = 1,
        nodEventDurationMs = 1200.0,
        headMotionObservedSec = 60.0,
    )
}
