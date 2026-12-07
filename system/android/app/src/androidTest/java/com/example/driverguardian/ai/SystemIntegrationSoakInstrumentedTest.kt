package com.example.driverguardian.ai

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.driverguardian.ai.alert.AlertPolicyConfig
import com.example.driverguardian.ai.alert.DrowsinessAlertCoordinator
import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.ai.fusion.WindowEvaluationEngine
import com.example.driverguardian.ai.neural.AiModelHealthStatus
import com.example.driverguardian.ai.neural.NeuralBranchConfig
import com.example.driverguardian.ai.neural.NeuralWindowSnapshot
import com.example.driverguardian.ai.neural.OnnxDrowsinessInferenceEngine
import com.example.driverguardian.ai.physical.model.PhysicalMetrics
import com.example.driverguardian.ai.physical.temporal.PitchSamplesSnapshot
import com.example.driverguardian.data.settings.SharedPreferencesOfflineAlertQueueStorage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.PI
import kotlin.math.sin

@RunWith(AndroidJUnit4::class)
class SystemIntegrationSoakInstrumentedTest {

    @Test
    fun testContinuous15MinuteOnnxAndAlertSoak() {
        val args = InstrumentationRegistry.getArguments()
        val durationSec = args.getString("soakDurationSec")?.toLongOrNull() ?: 900L
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val config = NeuralBranchConfig.DEFAULT
        val storage = SharedPreferencesOfflineAlertQueueStorage(context)
        val alertCoordinator = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(debounceConsecutiveTicks = 2, cooldownMs = 15_000L, maxSyncRetries = 3),
            storage = storage,
        )
        val windowEngine = WindowEvaluationEngine()

        // Pre-allocate 50 synthetic RGB CHW frames to avoid test-harness GC noise
        val framePool = List(50) { f ->
            ByteArray(config.chwBytesPerFrame) { b -> ((f * 19 + b * 7) and 0xFF).toByte() }
        }
        val fps = 30.0
        val sampleCount = 1801
        val times = DoubleArray(sampleCount) { it / fps }
        val pitch = DoubleArray(sampleCount) { 3.5 * sin(2.0 * PI * times[it]) }
        val pitchSnapshot = PitchSamplesSnapshot(
            times = times,
            values = pitch,
            timestamp = 60.0,
            windowSec = 60.0,
            minAmplitudeDeg = 2.0,
        )
        val physical = PhysicalMetrics(
            timestampSec = 61.0,
            faceDetected = true,
            eyeReady = true,
            mouthReady = true,
            headReady = true,
            headCalibrated = true,
            poseValid = true,
            ear = 0.24,
            eyeState = 0,
            perclosPct = 12.0,
            p80EarThreshold = 0.25,
            blinkRatePerMin = 14.0,
            blinkDetected = false,
            eyeClosureDurationMs = 0.0,
            eyeObservedSec = 58.0,
            blinkCount = 14,
            blinkDurationMs = 180.0,
            mar = 0.14,
            mouthState = 0,
            pomPct = 3.0,
            yawnDetected = false,
            yawningFrequencyPerMin = 0.0,
            mouthOpenDurationMs = 0.0,
            mouthObservedSec = 58.0,
            yawnCount = 0,
            yawnDurationMs = 0.0,
            pitchDeg = 1.0,
            yawDeg = 0.5,
            rollDeg = -0.3,
            overAngle = false,
            overAnglePct = 1.0,
            nodding = false,
            nodDetected = false,
            nodDurationMs = 0.0,
            noddingFrequencyPerMin = 0.0,
            headObservedSec = 58.0,
            nodCount = 0,
            nodEventDurationMs = 0.0,
            headMotionObservedSec = 60.0,
        )

        var totalRuns = 0
        var errorCount = 0
        var timeoutCount = 0
        val latencies = ArrayList<Double>(durationSec.toInt() + 16)
        val startMs = System.currentTimeMillis()
        var seqId = 45L

        OnnxDrowsinessInferenceEngine.fromAssets(context, config).use { engine ->
            assertTrue("Engine must initialize cleanly", engine.initialize())
            assertEquals(AiModelHealthStatus.READY, engine.health.value.status)

            while (true) {
                val elapsedMs = System.currentTimeMillis() - startMs
                if (elapsedMs >= durationSec * 1000L) break

                val tickStart = System.currentTimeMillis()
                seqId += 5L
                val windowSize = minOf(seqId.toInt(), 50)
                val frames = List(windowSize) { idx -> framePool[((seqId.toInt() - windowSize + idx) and 0x7FFFFFFF) % 50] }
                val evaluation = windowEngine.evaluateWindow(
                    nowSec = 61.0 + (elapsedMs / 1000.0),
                    elapsedSec = 61.0 + (elapsedMs / 1000.0),
                    physicalMetrics = physical,
                    blinkDurationsMs = doubleArrayOf(150.0, 180.0),
                    nodDurationsMs = doubleArrayOf(),
                    pitchSnapshot = pitchSnapshot,
                    neuralSnapshot = NeuralWindowSnapshot(generation = 1L, latestSeqId = seqId, frames = frames),
                    neuralClassifier = engine,
                )

                val score = evaluation.latestNeuralScore
                val latency = evaluation.onnxInferenceMs ?: 0.0
                val healthStatus = engine.health.value.status
                totalRuns++
                latencies.add(latency)
                if (score == null || !score.isFinite() || healthStatus == AiModelHealthStatus.ERROR) {
                    errorCount++
                }
                if (healthStatus == AiModelHealthStatus.TIMEOUT) {
                    timeoutCount++
                }

                // Feed alert coordinator every tick; inject periodic deterministic test event every 180s
                alertCoordinator.onPipelineEvaluation(
                    status = evaluation.status,
                    sessionId = 9999,
                    confidence = evaluation.fusionSummary?.primaryScore ?: score,
                    durationMs = 0,
                )
                if (totalRuns % 180 == 0) {
                    val evt = alertCoordinator.injectTestDrowsyEvent(sessionId = 9999)
                    if (evt != null) {
                        alertCoordinator.enqueueOfflineEvent(evt, "soak_offline_check")
                        alertCoordinator.acknowledgeCurrentAlert()
                        alertCoordinator.markEventSynced(evt.localId, remoteEventId = 50000 + totalRuns)
                    }
                }

                val rt = Runtime.getRuntime()
                val heapMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
                Log.i(
                    "DG_SOAK_15M",
                    "tick=$totalRuns elapsedSec=${elapsedMs / 1000} onnxMs=${"%.2f".format(latency)} " +
                        "probDrowsy=${"%.4f".format(score ?: -1.0)} status=${evaluation.status} " +
                        "health=$healthStatus cachedP4=${evaluation.cachedP4Count} heapMb=${"%.1f".format(heapMb)}",
                )

                // Pace at 1.0 Hz
                val sleepMs = 1000L - (System.currentTimeMillis() - tickStart)
                if (sleepMs > 0) Thread.sleep(sleepMs)
            }
        }

        val sorted = latencies.sorted()
        val p50 = sorted[sorted.size / 2]
        val p95 = sorted[(sorted.size * 95) / 100]
        val maxLat = sorted.last()
        val meanLat = sorted.average()
        Log.i(
            "DG_SOAK_15M",
            "SUMMARY totalRuns=$totalRuns errors=$errorCount timeouts=$timeoutCount " +
                "meanMs=${"%.2f".format(meanLat)} p50Ms=${"%.2f".format(p50)} " +
                "p95Ms=${"%.2f".format(p95)} maxMs=${"%.2f".format(maxLat)}",
        )
        assertTrue("Expected at least ${durationSec / 2} runs, got $totalRuns", totalRuns >= durationSec / 2)
        assertEquals("Expected 0 ONNX errors during soak test", 0, errorCount)
    }
}
