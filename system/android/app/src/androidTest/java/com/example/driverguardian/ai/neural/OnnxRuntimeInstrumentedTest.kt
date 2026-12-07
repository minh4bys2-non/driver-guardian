package com.example.driverguardian.ai.neural

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.driverguardian.ai.monitoring.DriverMonitoringEngine
import com.example.driverguardian.ai.monitoring.model.NeuralRuntimeState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs

/**
 * Android Instrumentation Test suite for Phase 5A:
 * 1. Verifies production `NeuralBranchConfig.DEFAULT` (CPU EP, XNNPACK disabled) creates OrtSession cleanly.
 * 2. Verifies exact numerical parity vs Desktop FP32 on deterministic inputs.
 * 3. Executes 100 consecutive incremental inferences verifying shapes, [0,1] bounds, 0 NaN/Inf, and latency.
 * 4. Verifies lazy ONNX initialization lifecycle in `DriverMonitoringEngine` (NOT_INITIALIZED -> READY only on startSession).
 */
@RunWith(AndroidJUnit4::class)
class OnnxRuntimeInstrumentedTest {

    companion object {
        private const val TAG = "Phase5A_InstTest"
        private const val FRAME_BYTES = 3 * 224 * 224
        private const val DESKTOP_FP32_STEP1_DROWSY = 0.6174871325492859
        private const val DESKTOP_FP32_STEP2_DROWSY = 0.7260201573371887
    }

    private fun buildDeterministicFrames(count: Int, mul: Int, add: Int): List<ByteArray> {
        val frames = ArrayList<ByteArray>(count)
        var globalIdx = 0L
        for (f in 0 until count) {
            val arr = ByteArray(FRAME_BYTES)
            for (j in 0 until FRAME_BYTES) {
                arr[j] = (((globalIdx * mul) + add) % 256L).toInt().toByte()
                globalIdx++
            }
            frames.add(arr)
        }
        return frames
    }

    @Test
    fun testDefaultConfigCreatesOrtSessionAndMatchesDesktopFp32Parity() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertFalse("Default config must disable XNNPACK to prevent SIGSEGV", NeuralBranchConfig.DEFAULT.enableXnnpack)

        val t0 = System.nanoTime()
        val classifier = OnnxNeuralClassifier.createFromAssets(ctx)
        val loadMs = (System.nanoTime() - t0) / 1_000_000.0
        try {
            assertEquals(NeuralBranchConfig.DEFAULT_MODEL_SHA256, classifier.modelSha256)
            val frames1 = buildDeterministicFrames(5, 31, 17)
            val frames2 = buildDeterministicFrames(5, 37, 29)

            val res1 = classifier.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 5L, frames = frames1)
            )
            assertNotNull(res1.probDrowsy)
            assertFalse(res1.probDrowsy!!.isNaN() || res1.probDrowsy!!.isInfinite())
            assertEquals(5, res1.cachedFrameCount)
            val diff1 = abs(res1.probDrowsy!! - DESKTOP_FP32_STEP1_DROWSY)
            assertTrue("Step 1 parity diff=$diff1 exceeds 1e-4", diff1 < 1e-4)

            val all10 = ArrayList<ByteArray>(10).apply { addAll(frames1); addAll(frames2) }
            val res2 = classifier.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 10L, frames = all10)
            )
            assertNotNull(res2.probDrowsy)
            assertFalse(res2.probDrowsy!!.isNaN() || res2.probDrowsy!!.isInfinite())
            assertEquals(10, res2.cachedFrameCount)
            val diff2 = abs(res2.probDrowsy!! - DESKTOP_FP32_STEP2_DROWSY)
            assertTrue("Step 2 parity diff=$diff2 exceeds 1e-4", diff2 < 1e-4)

            Log.i(TAG, "PARITY_PASS: loadMs=${"%.2f".format(loadMs)} diff1=$diff1 diff2=$diff2")
        } finally {
            classifier.close()
        }
    }

    @Test
    fun test100ConsecutiveIncrementalInferencesNoNanOrCrash() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val t0 = System.nanoTime()
        val classifier = OnnxNeuralClassifier.createFromAssets(ctx)
        val loadMs = (System.nanoTime() - t0) / 1_000_000.0
        try {
            val frames1 = buildDeterministicFrames(5, 31, 17)
            val frames2 = buildDeterministicFrames(5, 37, 29)
            val rolling = ArrayDeque<ByteArray>(50)
            var seqId = 0L
            val latencies = DoubleArray(100)

            for (step in 0 until 100) {
                val batch = if (step % 2 == 0) frames1 else frames2
                for (f in batch) {
                    if (rolling.size >= 50) rolling.removeFirst()
                    rolling.addLast(f)
                    seqId++
                }
                val res = classifier.predictAndUpdateCache(
                    NeuralWindowSnapshot(generation = 1L, latestSeqId = seqId, frames = rolling.toList())
                )
                assertNotNull("Step $step probDrowsy null", res.probDrowsy)
                val p = res.probDrowsy!!
                assertFalse("Step $step NaN/Inf", p.isNaN() || p.isInfinite())
                assertTrue("Step $step prob out of [0,1]: $p", p in 0.0..1.0)
                latencies[step] = res.latencyMs
            }

            val sorted = latencies.sorted()
            val meanMs = latencies.average()
            val p50Ms = sorted[50]
            val p95Ms = sorted[95]
            Log.i(
                TAG,
                "BENCH_100_PASS: loadMs=${"%.2f".format(loadMs)} meanMs=${"%.2f".format(meanMs)} " +
                    "p50Ms=${"%.2f".format(p50Ms)} p95Ms=${"%.2f".format(p95Ms)} " +
                    "minMs=${"%.2f".format(sorted.first())} maxMs=${"%.2f".format(sorted.last())}"
            )
        } finally {
            classifier.close()
        }
    }

    @Test
    fun testDriverMonitoringEngineLazyOnnxLifecycle() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = DriverMonitoringEngine(ctx)
        try {
            // Must NOT load ONNX eagerly upon construction (MainActivity launch)
            Thread.sleep(500)
            assertEquals(
                "ONNX must remain NOT_INITIALIZED before startSession()",
                NeuralRuntimeState.NOT_INITIALIZED,
                engine.runtimeState.value.neural,
            )

            // Start session -> triggers lazy background load -> READY
            engine.startSession(101)
            val deadline = System.currentTimeMillis() + 10_000L
            while (engine.runtimeState.value.neural != NeuralRuntimeState.READY && System.currentTimeMillis() < deadline) {
                Thread.sleep(50)
            }
            assertEquals(NeuralRuntimeState.READY, engine.runtimeState.value.neural)
            assertEquals(NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH, engine.diagnostics.value.onnxModelVariant)

            // Stop and start new session -> reuses OrtSession cleanly without crash
            engine.stopSession()
            engine.startSession(102)
            Thread.sleep(200)
            assertEquals(NeuralRuntimeState.READY, engine.runtimeState.value.neural)
            Log.i(TAG, "LAZY_LIFECYCLE_PASS: variant=${engine.diagnostics.value.onnxModelVariant}")
        } finally {
            engine.close()
        }
    }
}
