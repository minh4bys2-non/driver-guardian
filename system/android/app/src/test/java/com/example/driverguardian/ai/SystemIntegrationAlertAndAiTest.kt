package com.example.driverguardian.ai

import com.example.driverguardian.ai.alert.AlertPolicyConfig
import com.example.driverguardian.ai.alert.DrowsinessAlertCoordinator
import com.example.driverguardian.ai.alert.PendingDrowsinessEvent
import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.ai.fusion.WindowEvaluationEngine
import com.example.driverguardian.ai.neural.AiModelHealthStatus
import com.example.driverguardian.ai.neural.AiModelLoader
import com.example.driverguardian.ai.neural.NeuralBranchConfig
import com.example.driverguardian.ai.neural.NeuralWindowSnapshot
import com.example.driverguardian.ai.neural.OnnxDrowsinessInferenceEngine
import com.example.driverguardian.ai.neural.OnnxNeuralClassifier
import com.example.driverguardian.ai.physical.model.PhysicalMetrics
import com.example.driverguardian.ai.physical.temporal.PitchSamplesSnapshot
import com.example.driverguardian.data.settings.OfflineAlertQueueStorage
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.FileNotFoundException

class SystemIntegrationAlertAndAiTest {

    private class InMemoryQueueStorage : OfflineAlertQueueStorage {
        private var persisted: List<PendingDrowsinessEvent> = emptyList()
        override fun load(): List<PendingDrowsinessEvent> = persisted
        override fun save(events: List<PendingDrowsinessEvent>) {
            persisted = events.toList()
        }
    }

    @Test
    fun `alert coordinator enforces debounce, duplicate suppression, cooldown, and prolonged re-alert`() {
        var nowMs = 10_000L
        val coordinator = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(
                debounceConsecutiveTicks = 2,
                cooldownMs = 15_000L,
                maxSyncRetries = 3,
            ),
            clockMs = { nowMs },
        )

        // 1st DROWSY tick is suppressed by debounce
        val firstTick = coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.88, durationMs = 1200)
        assertNull(firstTick)
        assertFalse(coordinator.state.value.isAlertActive)

        // ALERT resets consecutive tick counter
        nowMs += 1_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.ALERT, sessionId = 42, confidence = 0.10, durationMs = 0))

        // 1st DROWSY again -> still suppressed
        nowMs += 1_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.90, durationMs = 1500))

        // 2nd consecutive DROWSY -> triggers alert!
        nowMs += 1_000L
        val triggered = coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.92, durationMs = 2000)
        assertNotNull(triggered)
        assertEquals(42, triggered!!.sessionId)
        assertFalse(triggered.isTestEvent)
        assertTrue(coordinator.state.value.isAlertActive)
        assertFalse(coordinator.state.value.isMuted)
        assertEquals(1, coordinator.state.value.totalTriggeredCount)

        // Duplicate suppression while alert is active and unacknowledged
        nowMs += 1_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.95, durationMs = 2500))

        // Mute keeps alert active but muted
        coordinator.muteCurrentAlert()
        assertTrue(coordinator.state.value.isAlertActive)
        assertTrue(coordinator.state.value.isMuted)

        // Acknowledge dismisses alert
        coordinator.acknowledgeCurrentAlert()
        assertFalse(coordinator.state.value.isAlertActive)
        assertTrue(coordinator.state.value.isAcknowledged)

        // Within 15s cooldown: 2 consecutive DROWSY ticks are still suppressed
        nowMs += 5_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.91, durationMs = 1800))
        nowMs += 1_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.91, durationMs = 2200))
        assertFalse(coordinator.state.value.isAlertActive)

        // After 15s cooldown passes: prolonged DROWSY re-alerts cleanly
        nowMs += 10_000L
        val reAlert = coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 42, confidence = 0.94, durationMs = 3000)
        assertNotNull(reAlert)
        assertTrue(coordinator.state.value.isAlertActive)
        assertEquals(2, coordinator.state.value.totalTriggeredCount)
    }

    @Test
    fun `offline queue persists across app restart, chains ack-before-sync, deduplicates in-flight, and dead-letters after maxRetries`() {
        var nowMs = 50_000L
        val storage = InMemoryQueueStorage()
        val coordinator1 = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(debounceConsecutiveTicks = 1, cooldownMs = 1_000L, maxSyncRetries = 3),
            clockMs = { nowMs },
            storage = storage,
        )

        // 1. Trigger event while offline (HTTP 503 / timeout)
        val event = coordinator1.injectTestDrowsyEvent(sessionId = 7, confidence = 0.96, durationMs = 2500)!!
        assertTrue(event.isTestEvent)
        coordinator1.enqueueOfflineEvent(event, "HTTP 503 Database unavailable")

        // 2. Driver acknowledges BEFORE backend sync succeeds
        coordinator1.acknowledgeCurrentAlert()
        assertFalse(coordinator1.state.value.isAlertActive)
        assertTrue(coordinator1.state.value.pendingOfflineQueue.first().pendingAcknowledge)

        // 3. Simulate app kill & restart with a brand new coordinator backed by the same storage
        val coordinator2 = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(debounceConsecutiveTicks = 1, cooldownMs = 1_000L, maxSyncRetries = 3),
            clockMs = { nowMs + 5_000L },
            storage = storage,
        )
        assertEquals(1, coordinator2.state.value.pendingOfflineQueue.size)
        val restored = coordinator2.getRetryableOfflineEvents().single()
        assertEquals(event.localId, restored.localId)
        assertTrue(restored.pendingAcknowledge)

        // 4. In-flight deduplication prevents concurrent double POST
        assertTrue(coordinator2.tryBeginSync(restored.localId))
        assertFalse(coordinator2.tryBeginSync(restored.localId))
        assertTrue(coordinator2.getRetryableOfflineEvents().isEmpty())
        coordinator2.finishSync(restored.localId)

        // 5. Network recovers -> sync succeeds and signals deferred acknowledge must be sent!
        val shouldChainAck = coordinator2.markEventSynced(restored.localId, remoteEventId = 9001)
        assertTrue(shouldChainAck)
        assertTrue(coordinator2.state.value.pendingOfflineQueue.isEmpty())
        assertTrue(storage.load().isEmpty())

        // 6. Exceeding max retries marks event as dead-letter (no infinite retry, no silent drop)
        nowMs += 10_000L
        val event2 = coordinator2.injectTestDrowsyEvent(sessionId = 7)!!
        coordinator2.enqueueOfflineEvent(event2, "err1")
        coordinator2.enqueueOfflineEvent(event2, "err2")
        coordinator2.enqueueOfflineEvent(event2, "err3")
        assertTrue(coordinator2.getRetryableOfflineEvents().isEmpty())
        assertEquals(1, coordinator2.state.value.deadLetterCount)
        assertTrue(coordinator2.state.value.pendingOfflineQueue.single().isPermanentlyFailed)
        assertEquals(1, coordinator2.clearDeadLetterEvents())
        assertTrue(coordinator2.state.value.pendingOfflineQueue.isEmpty())
    }

    @Test
    fun `black-box OnnxDrowsinessInferenceEngine tracks READY, TIMEOUT, UNAVAILABLE, and close`() {
        // 1. Missing file -> UNAVAILABLE
        val missingEngine = OnnxDrowsinessInferenceEngine(
            loader = AiModelLoader { throw FileNotFoundException("missing.onnx") },
        )
        assertEquals(AiModelHealthStatus.NOT_INITIALIZED, missingEngine.health.value.status)
        assertFalse(missingEngine.initialize())
        assertEquals(AiModelHealthStatus.UNAVAILABLE, missingEngine.health.value.status)

        // 2. Real FP32 model -> READY, then TIMEOUT when budget is 0ms
        val modelFile = listOf(
            File("src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("app/src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
        ).firstOrNull(File::isFile)
            ?: error("Missing main asset ${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}")
        val modelBytes = modelFile.readBytes()
        val testConfig = NeuralBranchConfig(enableXnnpack = false, intraOpNumThreads = 2, interOpNumThreads = 1)

        OnnxDrowsinessInferenceEngine(
            loader = AiModelLoader { OnnxNeuralClassifier(modelBytes, config = testConfig) },
            config = testConfig,
            inferenceTimeoutMs = 10_000L,
        ).use { engine ->
            assertTrue(engine.initialize())
            assertEquals(AiModelHealthStatus.READY, engine.health.value.status)
            assertEquals(NeuralBranchConfig.DEFAULT_MODEL_SHA256, engine.health.value.metadata.actualSha256)

            val frames = List(5) { ByteArray(testConfig.chwBytesPerFrame) { 64 } }
            val result = engine.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 5L, frames = frames),
            )
            assertNull(result.errorMessage)
            assertTrue(result.probDrowsy!!.isFinite())
            assertEquals(AiModelHealthStatus.READY, engine.health.value.status)
        }

        // 3. Post-inference timeout detection when inferenceTimeoutMs = 0
        OnnxDrowsinessInferenceEngine(
            loader = AiModelLoader { OnnxNeuralClassifier(modelBytes, config = testConfig) },
            config = testConfig,
            inferenceTimeoutMs = 0L,
        ).use { strictEngine ->
            assertTrue(strictEngine.initialize())
            val frames = List(5) { ByteArray(testConfig.chwBytesPerFrame) { 128.toByte() } }
            val result = strictEngine.predictAndUpdateCache(
                NeuralWindowSnapshot(generation = 1L, latestSeqId = 5L, frames = frames),
            )
            assertNull(result.errorMessage)
            assertEquals(AiModelHealthStatus.TIMEOUT, strictEngine.health.value.status)
            assertNotNull(strictEngine.health.value.lastErrorMessage)
        }
    }

    @Test
    fun `offline queue isolates events by ownerDriverId and stops retrying non-retryable errors`() {
        val storage = InMemoryQueueStorage()
        val coordinator = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(debounceConsecutiveTicks = 1, cooldownMs = 1_000L, maxSyncRetries = 3),
            storage = storage,
        )

        val driverAEvent = coordinator.injectTestDrowsyEvent(sessionId = 101, ownerDriverId = 11)!!
        coordinator.enqueueOfflineEvent(driverAEvent, "Network unreachable")

        // Account B (driverId=22) MUST NOT see or flush Account A's offline event
        assertTrue(coordinator.getRetryableOfflineEvents(currentDriverId = 22).isEmpty())

        // Account A (driverId=11) sees its own offline event with stable localId (used as client_event_id)
        val driverARetryable = coordinator.getRetryableOfflineEvents(currentDriverId = 11)
        assertEquals(1, driverARetryable.size)
        assertEquals(driverAEvent.localId, driverARetryable.single().localId)

        // Completed session (HTTP 404/409) marks event permanently failed immediately
        coordinator.markEventPermanentlyFailed(driverAEvent, "HTTP 404 Active driving session not found")
        assertTrue(coordinator.getRetryableOfflineEvents(currentDriverId = 11).isEmpty())
        assertEquals(1, coordinator.state.value.deadLetterCount)
    }

    @Test
    fun `persistent alert stays active even when AI temporarily returns ALERT or WAITING until acknowledged`() {
        var nowMs = 100_000L
        val coordinator = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(debounceConsecutiveTicks = 2, cooldownMs = 15_000L, maxSyncRetries = 3),
            clockMs = { nowMs },
        )

        // Trigger alert after 2 consecutive DROWSY ticks
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 88, confidence = 0.90, durationMs = 1000))
        nowMs += 1_000L
        val evt = coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 88, confidence = 0.92, durationMs = 2000)
        assertNotNull(evt)
        assertTrue(coordinator.state.value.isAlertActive)
        assertEquals(1, coordinator.state.value.totalTriggeredCount)

        // Simulate 60 seconds of fluctuating ALERT / WAITING / DROWSY without acknowledgement:
        // Alert MUST stay active and MUST NOT create duplicate events!
        repeat(60) { sec ->
            nowMs += 1_000L
            val status = when (sec % 3) {
                0 -> PipelineStatus.ALERT
                1 -> PipelineStatus.WAITING_FOR_VALID_WINDOW
                else -> PipelineStatus.DROWSY
            }
            val dup = coordinator.onPipelineEvaluation(status, sessionId = 88, confidence = 0.85, durationMs = 1500)
            assertNull("Must not spawn duplicate event while persistent alert is active", dup)
            assertTrue("Persistent alert must remain active until acknowledged", coordinator.state.value.isAlertActive)
        }
        assertEquals(1, coordinator.state.value.totalTriggeredCount)

        // Only explicit acknowledgement clears active alert
        coordinator.acknowledgeCurrentAlert()
        assertFalse(coordinator.state.value.isAlertActive)
        assertTrue(coordinator.state.value.isAcknowledged)
    }

    @Test
    fun `production monitoring path triggers persistent alert from real DROWSY WindowEvaluationEngine fixture`() {
        var nowMs = 200_000L
        val coordinator = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(debounceConsecutiveTicks = 2, cooldownMs = 15_000L, maxSyncRetries = 3),
            clockMs = { nowMs },
        )
        val windowEngine = WindowEvaluationEngine()
        val fps = 30.0
        val sampleCount = 1801
        val times = DoubleArray(sampleCount) { it / fps }
        val pitch = DoubleArray(sampleCount) { 8.0 * sin(2.0 * PI * 0.25 * times[it]) }
        val pitchSnapshot = PitchSamplesSnapshot(
            times = times,
            values = pitch,
            timestamp = 60.0,
            windowSec = 60.0,
            minAmplitudeDeg = 2.0,
        )
        // High-PERCLOS + high-yawn + nodding DROWSY physical fixture evaluated through production WindowEvaluationEngine
        val drowsyPhysical = PhysicalMetrics(
            timestampSec = 65.0,
            faceDetected = true,
            eyeReady = true,
            mouthReady = true,
            headReady = true,
            headCalibrated = true,
            poseValid = true,
            ear = 0.14,
            eyeState = 1,
            perclosPct = 55.0,
            p80EarThreshold = 0.25,
            blinkRatePerMin = 28.0,
            blinkDetected = true,
            eyeClosureDurationMs = 1800.0,
            eyeObservedSec = 58.0,
            blinkCount = 28,
            blinkDurationMs = 650.0,
            mar = 0.72,
            mouthState = 1,
            pomPct = 35.0,
            yawnDetected = true,
            yawningFrequencyPerMin = 6.0,
            mouthOpenDurationMs = 4200.0,
            mouthObservedSec = 58.0,
            yawnCount = 6,
            yawnDurationMs = 4500.0,
            pitchDeg = 18.0,
            yawDeg = 2.0,
            rollDeg = 1.0,
            overAngle = true,
            overAnglePct = 40.0,
            nodding = true,
            nodDetected = true,
            nodDurationMs = 2400.0,
            noddingFrequencyPerMin = 5.0,
            headObservedSec = 58.0,
            nodCount = 5,
            nodEventDurationMs = 2400.0,
            headMotionObservedSec = 60.0,
        )

        val modelFile = listOf(
            File("src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
            File("app/src/main/assets/${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}"),
        ).firstOrNull(File::isFile)
            ?: error("Missing main asset ${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}")
        val testConfig = NeuralBranchConfig(enableXnnpack = false, intraOpNumThreads = 2, interOpNumThreads = 1)
        val frames50 = List(50) { f -> ByteArray(testConfig.chwBytesPerFrame) { b -> ((f * 13 + b * 7) and 0xFF).toByte() } }

        OnnxDrowsinessInferenceEngine(
            loader = AiModelLoader { OnnxNeuralClassifier(modelFile.readBytes(), config = testConfig) },
            config = testConfig,
        ).use { engine ->
            assertTrue(engine.initialize())
            val eval1 = windowEngine.evaluateWindow(
                nowSec = 65.0,
                elapsedSec = 65.0,
                physicalMetrics = drowsyPhysical,
                blinkDurationsMs = doubleArrayOf(500.0, 650.0, 700.0),
                nodDurationsMs = doubleArrayOf(2000.0, 2400.0),
                pitchSnapshot = pitchSnapshot,
                neuralSnapshot = NeuralWindowSnapshot(generation = 1L, latestSeqId = 50L, frames = frames50),
                neuralClassifier = engine,
            )
            assertEquals("Fixture must produce real PipelineStatus.DROWSY", PipelineStatus.DROWSY, eval1.status)
            assertNull(
                coordinator.onPipelineEvaluation(
                    status = eval1.status,
                    sessionId = 500,
                    confidence = eval1.fusionSummary?.primaryScore,
                    durationMs = drowsyPhysical.eyeClosureDurationMs?.toInt(),
                    ownerDriverId = 61,
                ),
            )

            nowMs += 1_000L
            val eval2 = windowEngine.evaluateWindow(
                nowSec = 66.0,
                elapsedSec = 66.0,
                physicalMetrics = drowsyPhysical.copy(timestampSec = 66.0),
                blinkDurationsMs = doubleArrayOf(500.0, 650.0, 700.0),
                nodDurationsMs = doubleArrayOf(2000.0, 2400.0),
                pitchSnapshot = pitchSnapshot,
                neuralSnapshot = NeuralWindowSnapshot(generation = 1L, latestSeqId = 55L, frames = frames50),
                neuralClassifier = engine,
            )
            assertEquals(PipelineStatus.DROWSY, eval2.status)
            val triggered = coordinator.onPipelineEvaluation(
                status = eval2.status,
                sessionId = 500,
                confidence = eval2.fusionSummary?.primaryScore,
                durationMs = drowsyPhysical.eyeClosureDurationMs?.toInt(),
                ownerDriverId = 61,
            )
            assertNotNull("Production DROWSY path must trigger persistent alert on 2nd consecutive tick", triggered)
            assertFalse("Production alert must NOT be tagged isTestEvent", triggered!!.isTestEvent)
            assertTrue(coordinator.state.value.isAlertActive)
            assertEquals(1, coordinator.state.value.totalTriggeredCount)
        }
    }

    @Test
    fun `cooldown starts from acknowledgement time so prolonged alert does not immediately re-trigger`() {
        var nowMs = 10_000L
        val coordinator = DrowsinessAlertCoordinator(
            config = AlertPolicyConfig(
                debounceConsecutiveTicks = 2,
                cooldownMs = 15_000L,
                maxSyncRetries = 3,
            ),
            clockMs = { nowMs },
        )

        // Trigger alert at t=11s
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 99, confidence = 0.90, durationMs = 1500))
        nowMs += 1_000L
        val first = coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 99, confidence = 0.92, durationMs = 2000)
        assertNotNull(first)

        // Alert remains active for 20s (> 15s cooldown) before driver acknowledges at t=31s
        nowMs += 20_000L
        coordinator.acknowledgeCurrentAlert()
        assertFalse(coordinator.state.value.isAlertActive)

        // 2s & 3s after acknowledge: continuous DROWSY ticks must still be suppressed by post-ack 15s cooldown
        nowMs += 2_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 99, confidence = 0.93, durationMs = 2100))
        nowMs += 1_000L
        assertNull(coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 99, confidence = 0.93, durationMs = 2200))
        assertFalse(coordinator.state.value.isAlertActive)

        // After full 15s post-acknowledge (t=46s+), prolonged DROWSY re-triggers cleanly
        nowMs += 13_000L
        val second = coordinator.onPipelineEvaluation(PipelineStatus.DROWSY, sessionId = 99, confidence = 0.95, durationMs = 2500)
        assertNotNull(second)
        assertEquals(2, coordinator.state.value.totalTriggeredCount)
    }
}
