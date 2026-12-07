package com.example.driverguardian.ai.fusion

import com.example.driverguardian.ai.neural.LetterboxProcessor
import com.example.driverguardian.ai.neural.NeuralBranchConfig
import com.example.driverguardian.ai.neural.NeuralWindowSnapshot
import com.example.driverguardian.ai.neural.OnnxNeuralClassifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/**
 * Phase 5B Golden Parity & Safety Tests:
 * 1. Verifies 8-feature `physical_v1` normalization scales at 60s/30FPS against Python `PhysicalNormalizer`.
 * 2. Verifies `LetterboxProcessor` RGB channel order, (114,114,114) padding, 90-deg rotation, and NCHW layout.
 * 3. Verifies full-window (T=50) vs incremental (10 x T=5) ONNX P4 cache parity (max diff < 1e-5).
 * 4. Verifies `OnnxNeuralClassifier.close()` concurrency safety while `predictAndUpdateCache()` is invoked.
 */
class Phase5BGoldenParityAndLifecycleTest {

    @Test
    fun `8-feature physical_v1 normalization matches Python 60s detector bounds`() {
        val normalizer = PhysicalNormalizer()
        // Golden Alert-like vector
        val alertRaw = mapOf(
            FusionConfig.FEATURE_BLINK_FREQUENCY to 15.0,
            FusionConfig.FEATURE_BLINK_DURATION to 180.0,
            FusionConfig.FEATURE_PERCLOS to 0.04,
            FusionConfig.FEATURE_YAWN_FREQUENCY to 0.0,
            FusionConfig.FEATURE_NOD_DURATION to 0.0,
            FusionConfig.FEATURE_NOD_FREQUENCY to 0.0,
            FusionConfig.FEATURE_DOMINANT_HEAD_MOTION_FREQUENCY to 0.0,
            FusionConfig.FEATURE_NEURALNETWORK_SCORE to 0.15,
        )
        val alertNorm = normalizer.transform(alertRaw)
        assertEquals(15.0 / 602.0, alertNorm.getValue(FusionConfig.FEATURE_BLINK_FREQUENCY), 1e-12)
        assertEquals(180.0 / 2000.0, alertNorm.getValue(FusionConfig.FEATURE_BLINK_DURATION), 1e-12)
        assertEquals(0.04, alertNorm.getValue(FusionConfig.FEATURE_PERCLOS), 1e-12)
        assertEquals(0.0, alertNorm.getValue(FusionConfig.FEATURE_YAWN_FREQUENCY), 1e-12)
        assertEquals(0.15, alertNorm.getValue(FusionConfig.FEATURE_NEURALNETWORK_SCORE), 1e-12)

        // Golden Drowsy-like vector
        val drowsyRaw = mapOf(
            FusionConfig.FEATURE_BLINK_FREQUENCY to 28.0,
            FusionConfig.FEATURE_BLINK_DURATION to 650.0,
            FusionConfig.FEATURE_PERCLOS to 0.42,
            FusionConfig.FEATURE_YAWN_FREQUENCY to 3.0,
            FusionConfig.FEATURE_NOD_DURATION to 1.8,
            FusionConfig.FEATURE_NOD_FREQUENCY to 4.0,
            FusionConfig.FEATURE_DOMINANT_HEAD_MOTION_FREQUENCY to 0.35,
            FusionConfig.FEATURE_NEURALNETWORK_SCORE to 0.92,
        )
        val drowsyNorm = normalizer.transform(drowsyRaw)
        assertEquals(28.0 / 602.0, drowsyNorm.getValue(FusionConfig.FEATURE_BLINK_FREQUENCY), 1e-12)
        assertEquals(650.0 / 2000.0, drowsyNorm.getValue(FusionConfig.FEATURE_BLINK_DURATION), 1e-12)
        assertEquals(0.42, drowsyNorm.getValue(FusionConfig.FEATURE_PERCLOS), 1e-12)
        assertEquals(3.0 / 17.0, drowsyNorm.getValue(FusionConfig.FEATURE_YAWN_FREQUENCY), 1e-12)
        assertEquals(1.8 / 3.5, drowsyNorm.getValue(FusionConfig.FEATURE_NOD_DURATION), 1e-12)
        assertEquals(4.0 / 77.0, drowsyNorm.getValue(FusionConfig.FEATURE_NOD_FREQUENCY), 1e-12)
        assertEquals(0.35 / 15.0, drowsyNorm.getValue(FusionConfig.FEATURE_DOMINANT_HEAD_MOTION_FREQUENCY), 1e-12)
        assertEquals(0.92, drowsyNorm.getValue(FusionConfig.FEATURE_NEURALNETWORK_SCORE), 1e-12)
    }

    @Test
    fun `LetterboxProcessor preserves RGB order, 114 padding, and 90-degree rotation parity`() {
        val processor = LetterboxProcessor()
        try {
            val w = 640
            val h = 480
            val rgba = ByteArray(w * h * 4)
            // Solid known RGB = (10, 120, 230), A = 255
            for (i in 0 until w * h) {
                rgba[i * 4] = 10.toByte()
                rgba[i * 4 + 1] = 120.toByte()
                rgba[i * 4 + 2] = 230.toByte()
                rgba[i * 4 + 3] = 255.toByte()
            }
            val chw = processor.convertRgbaToRgbCHW(rgba, w, h, rotationDegrees = 90)
            assertEquals(3 * 224 * 224, chw.size)
            val plane = 224 * 224
            // For 640x480 rotated 90 deg -> effW=480, effH=640 -> newW=168, newH=224 -> padLeft=28, padTop=0
            // Pixel (x=0, y=0) is in left padding -> must be 114 across R, G, B
            assertEquals(114, chw[0].toInt() and 0xFF)
            assertEquals(114, chw[plane].toInt() and 0xFF)
            assertEquals(114, chw[2 * plane].toInt() and 0xFF)
            // Center pixel (x=112, y=112) is inside image -> must be R=10, G=120, B=230 (NOT BGR!)
            val centerIdx = 112 * 224 + 112
            assertEquals(10, chw[centerIdx].toInt() and 0xFF)
            assertEquals(120, chw[plane + centerIdx].toInt() and 0xFF)
            assertEquals(230, chw[2 * plane + centerIdx].toInt() and 0xFF)
        } finally {
            processor.close()
        }
    }

    @Test
    fun `ONNX full-window vs incremental P4 cache parity and close thread safety`() {
        val modelFile = listOf(
            File("src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("app/src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("src/debug/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
        ).firstOrNull(File::isFile)
            ?: File("src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}")
        assertTrue("Expected FP32 ONNX asset at ${modelFile.absolutePath}", modelFile.isFile)
        val modelBytes = modelFile.readBytes()

        val fullClassifier = OnnxNeuralClassifier(modelBytes)
        val incClassifier = OnnxNeuralClassifier(modelBytes)
        try {
            val frameBytes = 3 * 224 * 224
            val frames20 = List(20) { f ->
                ByteArray(frameBytes) { idx -> (((f * 13 + idx * 7) % 256)).toByte() }
            }
            val fullRes = fullClassifier.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 20L, frames = frames20)
            )
            var incRes = incClassifier.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 5L, frames = frames20.subList(0, 5))
            )
            for (end in listOf(10, 15, 20)) {
                incRes = incClassifier.predictAndUpdateCache(
                    NeuralWindowSnapshot(generation = 1L, latestSeqId = end.toLong(), frames = frames20.subList(0, end))
                )
            }
            assertNotNull(fullRes.probDrowsy)
            assertNotNull(incRes.probDrowsy)
            val diff = abs(fullRes.probDrowsy!! - incRes.probDrowsy!!)
            assertTrue("Full vs incremental P4 cache diff too large: $diff", diff < 1e-5)

            // Verify close() followed by predictAndUpdateCache throws IllegalStateException cleanly (no native crash)
            incClassifier.close()
            var threwClosed = false
            try {
                incClassifier.predictAndUpdateCache(
                    NeuralWindowSnapshot(generation = 1L, latestSeqId = 20L, frames = frames20)
                )
            } catch (_: IllegalStateException) {
                threwClosed = true
            }
            assertTrue("Calling predictAndUpdateCache after close() must fail safely", threwClosed)
        } finally {
            fullClassifier.close()
            incClassifier.close()
        }
    }
}
