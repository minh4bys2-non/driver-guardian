package com.example.driverguardian.ui.monitoring

import androidx.camera.core.Preview
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import com.example.driverguardian.ai.monitoring.MonitoringEngineControl
import com.example.driverguardian.ai.monitoring.CameraPermissionState
import com.example.driverguardian.ai.monitoring.model.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.junit.Assert.*
import org.junit.Test

class MonitoringViewModelTest {
    private class FakeEngine : MonitoringEngineControl {
        override val snapshot = MutableStateFlow<MonitoringSnapshot?>(null)
        override val runtimeState = MutableStateFlow(MonitoringRuntimeState())
        override val diagnostics = MutableStateFlow(MonitoringDiagnostics())
        var starts = mutableListOf<Int>()
        var permissions = mutableListOf<CameraPermissionState>()
        var stops = 0
        var attaches = 0
        var detaches = 0
        override fun startSession(sessionId: Int) { starts += sessionId }
        override fun updatePermission(permission: CameraPermissionState) { permissions += permission }
        override fun attachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) { attaches++ }
        override fun detachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) { detaches++ }
        override fun stopSession() { stops++ }
        override fun close() = Unit
    }

    @Test fun oneSessionStartsOnceAndPermissionRecoveryDoesNotRestartSensor() {
        val engine = FakeEngine(); val vm = MonitoringViewModel(engine)
        vm.startSession(10)
        vm.startSession(10)
        vm.updatePermission(CameraPermissionState.DENIED)
        vm.updatePermission(CameraPermissionState.GRANTED)
        vm.updatePermission(CameraPermissionState.GRANTED)
        assertEquals(listOf(10), engine.starts)
        assertEquals(listOf(CameraPermissionState.DENIED, CameraPermissionState.GRANTED), engine.permissions)
        assertEquals(0, engine.stops)
    }

    @Test fun sessionChangeStopsOldAndStartsFreshCalibration() {
        val engine = FakeEngine(); val vm = MonitoringViewModel(engine)
        vm.startSession(1); vm.startSession(2)
        assertEquals(listOf(1, 2), engine.starts)
        assertEquals(1, engine.stops)
    }

    @Test fun rotationReentryKeepsSessionAndMonotonicDuration() {
        val engine = FakeEngine()
        var now = 10_000_000_000L
        val vm = MonitoringViewModel(engine) { now }
        vm.startSession(42, 7)
        now += 5_000_000_000L
        // The recreated ActiveDrivingScreen repeats this effect with the same backend session.
        vm.startSession(42, 7)
        assertEquals(12L, vm.elapsedSeconds())
        assertEquals(listOf(42), engine.starts)
        assertEquals(0, engine.stops)
        now += 90_000_000_000L
        vm.startSession(42)
        assertEquals(102L, vm.elapsedSeconds())
    }

    @Test fun previewAttachAndDetachAreDelegatedWithoutStoppingSession() {
        val engine = FakeEngine()
        val vm = MonitoringViewModel(engine)
        val owner = object : LifecycleOwner {
            private val registry = LifecycleRegistry(this)
            override val lifecycle: Lifecycle get() = registry
        }
        val surface = Preview.SurfaceProvider { }

        vm.startSession(7)
        vm.attachCamera(owner, surface)
        vm.detachCamera(owner, surface)

        assertEquals(1, engine.attaches)
        assertEquals(1, engine.detaches)
        assertEquals(0, engine.stops)
        assertEquals(listOf(7), engine.starts)
    }

    @Test fun stopIsIdempotent() {
        val engine = FakeEngine(); val vm = MonitoringViewModel(engine)
        vm.startSession(1); vm.stopSession(); vm.stopSession()
        assertEquals(1, engine.stops)
    }
}
