package com.example.driverguardian.ai.monitoring.camera

import com.example.driverguardian.ai.physical.model.LandmarkPoint
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import org.junit.Assert.*
import org.junit.Test

class CameraGeometryTest {
    @Test fun rotatedSizeHonorsRightAngles() {
        assertEquals(640 to 480, CameraFrameGeometry.rotatedSize(640, 480, 0))
        assertEquals(480 to 640, CameraFrameGeometry.rotatedSize(640, 480, 90))
        assertEquals(640 to 480, CameraFrameGeometry.rotatedSize(640, 480, 180))
        assertEquals(480 to 640, CameraFrameGeometry.rotatedSize(640, 480, 270))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rotatedSizeRejectsNonRightAngle() { CameraFrameGeometry.rotatedSize(640, 480, 45) }

    @Test fun adapterPreservesAlgorithmicLeftRightWithoutMirroring() {
        val input = listOf(
            NormalizedLandmark.create(0.20f, 0.25f, -0.1f),
            NormalizedLandmark.create(0.80f, 0.75f, 0.1f),
        )
        val output = MediaPipeLandmarkAdapter.toPixelLandmarks(input, 100, 200)
        assertEquals(LandmarkPoint(20f, 50f, -0.1f), output[0])
        assertEquals(LandmarkPoint(80f, 150f, 0.1f), output[1])
        assertTrue(output[0].x < output[1].x)
    }

    @Test fun mediaPipeRotationUsesUprightDimensionsWithoutApplyingRotationTwice() {
        // ImageProcessingOptions performs the only pixel rotation. Landmarks are then scaled
        // directly in the resulting upright coordinate system.
        val (uprightWidth, uprightHeight) = CameraFrameGeometry.rotatedSize(640, 480, 90)
        val output = MediaPipeLandmarkAdapter.toPixelLandmarks(
            listOf(NormalizedLandmark.create(0.20f, 0.30f, 0f)),
            uprightWidth,
            uprightHeight,
        ).single()

        assertEquals(96f, output.x, 0.001f)
        assertEquals(192f, output.y, 0.001f)
    }

}
