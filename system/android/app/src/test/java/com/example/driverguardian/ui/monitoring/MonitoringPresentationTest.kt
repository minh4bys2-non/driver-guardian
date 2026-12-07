package com.example.driverguardian.ui.monitoring

import com.example.driverguardian.ai.fusion.FusionConfig
import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.ai.fusion.WindowEvaluationSnapshot
import com.example.driverguardian.ai.monitoring.model.*
import com.example.driverguardian.ai.physical.model.PhysicalMetrics
import org.junit.Assert.*
import org.junit.Test

class MonitoringPresentationTest {
    @Test fun nullMetricsRemainPlaceholdersAndDomainsStaySeparate() {
        val p = MonitoringPresentation.from(null, MonitoringRuntimeState(
            camera = CameraRuntimeState.AVAILABLE,
            face = FaceRuntimeState.NO_FACE,
            sensor = SensorRuntimeState.UNAVAILABLE,
        ), MonitoringDiagnostics())
        assertEquals("—", p.ear)
        assertEquals("—", p.perclos)
        assertEquals("—", p.headPose)
        assertEquals("Không thấy khuôn mặt", p.faceStatus)
        assertEquals("DEMO: cảnh báo nguy hiểm", p.dangerActionLabel)
        assertEquals("WARMUP", p.compactWindowStatus)
    }

    @Test fun compactWindowStatusFormatsAccuratelyAcrossPhases() {
        fun createEval(status: PipelineStatus, elapsed: Double, window: Double = 60.0): WindowEvaluationSnapshot =
            WindowEvaluationSnapshot(
                evaluatedAtSec = elapsed,
                elapsedSec = elapsed,
                windowSec = window,
                status = status,
                neuralBufferSize = 0,
                cachedP4Count = 0,
                latestDeltaFramesCount = 0,
                latestNeuralScore = null,
                onnxInferenceMs = 0.0,
                lazyFftMs = 0.0,
                workerTotalMs = 0.0,
                onnxModelVariant = "test",
                headMotionMetrics = null,
                rawFeatures = null,
                normalizedFeatures = null,
                fusionSummary = null,
                lastSkipReason = null,
            )

        val warmupP = MonitoringPresentation.from(
            MonitoringSnapshot(null, null, 15.0, createEval(PipelineStatus.WARMING_UP, 15.2, 60.0)),
            MonitoringRuntimeState(),
            MonitoringDiagnostics(),
        )
        assertEquals("WARMUP 15s/60s", warmupP.compactWindowStatus)

        val waitValidP = MonitoringPresentation.from(
            MonitoringSnapshot(null, null, 48.0, createEval(PipelineStatus.WAITING_FOR_VALID_WINDOW, 48.0, 60.0)),
            MonitoringRuntimeState(),
            MonitoringDiagnostics(),
        )
        assertEquals("WAIT VALID 48s/60s", waitValidP.compactWindowStatus)

        val alertP = MonitoringPresentation.from(
            MonitoringSnapshot(null, null, 60.0, createEval(PipelineStatus.ALERT, 60.0, 60.0)),
            MonitoringRuntimeState(),
            MonitoringDiagnostics(),
        )
        assertEquals("ALERT", alertP.compactWindowStatus)

        val drowsyP = MonitoringPresentation.from(
            MonitoringSnapshot(null, null, 61.0, createEval(PipelineStatus.DROWSY, 61.0, 60.0)),
            MonitoringRuntimeState(),
            MonitoringDiagnostics(),
        )
        assertEquals("DROWSY", drowsyP.compactWindowStatus)
    }

    @Test fun missingPhysicalDataAndTimebaseAreExplicitNotFabricated() {
        val p = MonitoringPresentation.from(null, MonitoringRuntimeState(), MonitoringDiagnostics())
        assertTrue(p.timebaseStatus.contains("UNVERIFIED"))
    }

    @Test fun onnxLoadFailureIsShownExplicitlyWithoutFabricatedScore() {
        val p = MonitoringPresentation.from(
            snapshot = null,
            state = MonitoringRuntimeState(),
            diagnostics = MonitoringDiagnostics(onnxErrorMessage = "checksum mismatch"),
        )

        assertTrue(p.neuralSummary.contains("Lỗi ONNX FP32"))
        assertTrue(p.neuralSummary.contains("checksum mismatch"))
        assertTrue(p.neuralSummary.contains("Physical Branch vẫn hoạt động"))
    }

    @Test fun performanceExposesCameraPipelineButNotOptionalDeviceMotion() {
        val p = MonitoringPresentation.from(
            MonitoringSnapshot(null, null, 1.0),
            MonitoringRuntimeState(),
            MonitoringDiagnostics(cameraFps = 12.5, inferenceMs = 7.0, sensorHz = 50.0),
        )
        assertTrue(p.performance.contains("Camera 12.5 FPS"))
        assertTrue(p.performance.contains("MediaPipe 7.0 ms"))
        assertFalse(p.performance.contains("Sensor"))
    }

    @Test
    fun warmupOrInvalidWindowDoesNotExposeScores() {
        val warmupPresentation = MonitoringPresentation.from(
            snapshot = null,
            state = MonitoringRuntimeState(),
            diagnostics = MonitoringDiagnostics(),
        )
        assertEquals(8, warmupPresentation.featureScores.size)
        assertTrue(warmupPresentation.featureScores.all { it.normalizedScore == null })
        assertTrue(warmupPresentation.featureScores.all { it.scoreText == "-" })

        fun createEval(status: PipelineStatus): WindowEvaluationSnapshot =
            WindowEvaluationSnapshot(
                evaluatedAtSec = 30.0,
                elapsedSec = 30.0,
                windowSec = 60.0,
                status = status,
                neuralBufferSize = 20,
                cachedP4Count = 10,
                latestDeltaFramesCount = 2,
                latestNeuralScore = 0.1,
                onnxInferenceMs = 5.0,
                lazyFftMs = 1.0,
                workerTotalMs = 6.0,
                onnxModelVariant = "test",
                headMotionMetrics = null,
                rawFeatures = null,
                normalizedFeatures = null,
                fusionSummary = null,
                lastSkipReason = "warmup",
            )

        val waitPresentation = MonitoringPresentation.from(
            snapshot = MonitoringSnapshot(null, null, 30.0, createEval(PipelineStatus.WAITING_FOR_VALID_WINDOW)),
            state = MonitoringRuntimeState(),
            diagnostics = MonitoringDiagnostics(),
        )
        assertEquals(8, waitPresentation.featureScores.size)
        assertTrue(waitPresentation.featureScores.all { it.normalizedScore == null })
        assertTrue(waitPresentation.featureScores.all { it.scoreText == "-" })
    }

    @Test
    fun validWindowExposesAll8FeatureScores() {
        val rawMap = FusionConfig.FEATURES.associateWith { 10.0 }
        val normMap = FusionConfig.FEATURES.associateWith { 0.25 }
        val validEval = WindowEvaluationSnapshot(
            evaluatedAtSec = 61.0,
            elapsedSec = 61.0,
            windowSec = 60.0,
            status = PipelineStatus.ALERT,
            neuralBufferSize = 50,
            cachedP4Count = 50,
            latestDeltaFramesCount = 5,
            latestNeuralScore = 0.25,
            onnxInferenceMs = 8.0,
            lazyFftMs = 1.5,
            workerTotalMs = 10.0,
            onnxModelVariant = "test",
            headMotionMetrics = null,
            rawFeatures = rawMap,
            normalizedFeatures = normMap,
            fusionSummary = null,
            lastSkipReason = null,
        )

        val alertPresentation = MonitoringPresentation.from(
            snapshot = MonitoringSnapshot(null, null, 61.0, validEval),
            state = MonitoringRuntimeState(),
            diagnostics = MonitoringDiagnostics(),
        )

        assertEquals(8, alertPresentation.featureScores.size)
        assertTrue(alertPresentation.featureScores.all { it.normalizedScore != null })
        assertTrue(alertPresentation.featureScores.all { it.scoreText == "0.250" })
    }

    @Test
    fun perclosDiagnosticsDistinguishCalibrationGapMissingWindowAndValidZero() {
        val calibrating = physical().copy(
            eyeReady = false,
            eyeCalibrationSamples = 12,
            eyeCalibrationSamplesRequired = 300,
        )
        val calibrationPresentation = present(calibrating)
        assertTrue(calibrationPresentation.perclosStatus.contains("CALIBRATING"))
        assertTrue(calibrationPresentation.perclosStatus.contains("12/300"))

        val readyWithoutValue = calibrating.copy(eyeReady = true, perclosPct = null)
        assertTrue(present(readyWithoutValue, cameraGapSec = 0.75).perclosStatus.contains("GAP_TOO_LARGE"))
        assertTrue(present(readyWithoutValue, cameraGapSec = 0.05).perclosStatus.contains("NO_CONTINUOUS_WINDOW"))

        val validZero = readyWithoutValue.copy(perclosPct = 0.0, eyeObservedSec = 2.0)
        val validPresentation = present(validZero)
        assertEquals("0.0%", validPresentation.perclos)
        assertTrue(validPresentation.perclosStatus.contains("VALID"))
    }

    private fun present(physical: PhysicalMetrics, cameraGapSec: Double? = null) =
        MonitoringPresentation.from(
            MonitoringSnapshot(physical, null, physical.timestampSec),
            MonitoringRuntimeState(),
            MonitoringDiagnostics(cameraGapSec = cameraGapSec),
        )

    private fun physical() = PhysicalMetrics(
        timestampSec = 1.0,
        faceDetected = true,
        eyeReady = true,
        mouthReady = false,
        headReady = false,
        headCalibrated = false,
        ear = 0.3,
        eyeState = 0,
        perclosPct = null,
        p80EarThreshold = 0.1,
        blinkRatePerMin = 0.0,
        blinkDetected = false,
        eyeClosureDurationMs = 0.0,
        mar = null,
        mouthState = null,
        pomPct = null,
        yawnDetected = false,
        yawningFrequencyPerMin = null,
        mouthOpenDurationMs = null,
        pitchDeg = null,
        yawDeg = null,
        rollDeg = null,
        overAngle = null,
        overAnglePct = null,
        nodding = null,
        nodDetected = false,
        nodDurationMs = null,
        noddingFrequencyPerMin = null,
    )
}
