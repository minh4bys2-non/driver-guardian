package com.example.driverguardian.ai.physical

import com.example.driverguardian.ai.physical.temporal.AdaptiveHmmFsm
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AdaptiveHmmFsmTest {

    @Test
    fun testEyeCalibrationAndPerclosCalculation() {
        val detector = AdaptiveHmmFsm(mode = "eye", fps = 30, initDurationSec = 0.5) // 15 frames init
        var t = 0.0

        // Supply 14 frames of EAR ~ 0.32 -> not initialized yet
        for (i in 0 until 14) {
            t += 1.0 / 30.0
            val res = detector.process(0.32, t)
            assertFalse(res.initialized)
            assertNull(res.p80Threshold)
        }

        // 15th frame -> initializes!
        t += 1.0 / 30.0
        val res15 = detector.process(0.32, t)
        assertTrue("Detector must be initialized on 15th frame", res15.initialized)
        assertNotNull(res15.p80Threshold)
        assertNotNull(detector.normal)
        assertTrue("Normal EAR must be ~0.32", detector.normal!! > 0.28)

        // Safety guard: if value >= normal * 0.75, state must be 0
        t += 1.0 / 30.0
        val resGuard = detector.process(0.30, t)
        assertEquals("Safety guard forces state 0 for open eye", 0, resGuard.state)
    }

    @Test
    fun testMouthModePomCalculation() {
        val detector = AdaptiveHmmFsm(mode = "mouth", fps = 30, initDurationSec = 0.5)
        var t = 0.0
        for (i in 0 until 15) {
            t += 1.0 / 30.0
            detector.process(0.18, t)
        }
        assertTrue(detector.initialized)

        // Yawning value 0.65 -> state 1
        t += 1.0 / 30.0
        val res = detector.process(0.65, t)
        assertEquals(1, res.state)
    }

    @Test
    fun testResetClearsState() {
        val detector = AdaptiveHmmFsm(mode = "eye", fps = 30, initDurationSec = 0.5)
        var t = 0.0
        for (i in 0 until 15) {
            t += 1.0 / 30.0
            detector.process(0.32, t)
        }
        assertTrue(detector.initialized)

        detector.reset()
        assertFalse(detector.initialized)
        assertNull(detector.normal)
        assertNull(detector.eventReference)
    }

    @Test
    fun perclosRespondsToControlledOpenAndClosedEyeSequence() {
        val detector = AdaptiveHmmFsm(mode = "eye", fps = 20, initDurationSec = 0.5)
        var time = 0.0
        repeat(10) {
            time += 0.05
            detector.process(0.32, time)
        }
        repeat(20) {
            time += 0.05
            detector.process(0.32, time)
        }
        val openOnly = detector.process(0.32, time + 0.05)
        assertEquals(0.0, openOnly.perclos!!, 1e-6)
        time += 0.05

        var closed = openOnly
        repeat(20) {
            time += 0.05
            closed = detector.process(0.04, time)
        }
        assertNotNull(closed.perclos)
        assertTrue("Closed-eye time must increase PERCLOS", closed.perclos!! > 40.0)

        repeat(20) {
            time += 0.05
            closed = detector.process(0.32, time)
        }
        assertTrue("New open-eye time must reduce the ratio", closed.perclos!! < 40.0)
    }

    @Test
    fun perclosHistorySurvivesNormalUpdatesButRejectsConfiguredLargeGap() {
        val detector = AdaptiveHmmFsm(mode = "eye", fps = 10, initDurationSec = 0.4, maxGapSec = 0.25)
        var time = 0.0
        repeat(4) { time += 0.1; detector.process(0.30, time) }
        repeat(4) { time += 0.1; detector.process(0.03, time) }
        val beforeGap = detector.process(0.03, time + 0.1)
        assertNotNull(beforeGap.perclos)
        val afterGap = detector.process(0.03, time + 1.0)
        assertEquals(beforeGap.observedSeconds, afterGap.observedSeconds, 1e-6)
        assertEquals(beforeGap.perclos!!, afterGap.perclos!!, 1e-6)
    }
}
