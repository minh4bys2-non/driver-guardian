package com.example.driverguardian.ai.monitoring.camera

import android.view.Surface
import org.junit.Assert.assertEquals
import org.junit.Test

class CameraXHardwareConfigTest {

    @Test
    fun testHardwareResolutionConstants() {
        assertEquals(640, CameraXHardwareConfig.TARGET_WIDTH)
        assertEquals(480, CameraXHardwareConfig.TARGET_HEIGHT)
        assertEquals(4, CameraXHardwareConfig.CHANNELS_RGBA)
        assertEquals(640 * 480 * 4, CameraXHardwareConfig.FRAME_BYTES_RGBA)
    }

    @Test
    fun targetRotationSupportsPortraitAndLandscapeWithoutCoercion() {
        listOf(
            Surface.ROTATION_0,
            Surface.ROTATION_90,
            Surface.ROTATION_180,
            Surface.ROTATION_270,
        ).forEach { rotation ->
            assertEquals(rotation, CameraXHardwareConfig.resolveTargetRotation(rotation))
        }
        assertEquals(Surface.ROTATION_0, CameraXHardwareConfig.resolveTargetRotation(-1))
    }
}
