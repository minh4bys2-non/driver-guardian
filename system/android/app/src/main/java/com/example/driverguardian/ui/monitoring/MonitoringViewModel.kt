package com.example.driverguardian.ui.monitoring

import androidx.camera.core.Preview
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.ViewModel
import com.example.driverguardian.ai.monitoring.CameraPermissionState
import com.example.driverguardian.ai.monitoring.MonitoringEngineControl
import com.example.driverguardian.ai.monitoring.ThreadDebugLogger

class MonitoringViewModel(
    private val engine: MonitoringEngineControl,
    private val monotonicNanos: () -> Long = System::nanoTime,
) : ViewModel() {
    val snapshot = engine.snapshot
    val runtimeState = engine.runtimeState
    val diagnostics = engine.diagnostics
    val balanceBrightnessEnabled = engine.balanceBrightnessEnabled

    private var activeSessionId: Int? = null
    private var permission = CameraPermissionState.UNKNOWN
    private var startedNanos: Long? = null
    private var initialSeconds: Long = 0L

    fun elapsedSeconds(): Long {
        val started = startedNanos ?: return initialSeconds
        return initialSeconds + ((monotonicNanos() - started) / 1_000_000_000L).coerceAtLeast(0L)
    }

    fun startSession(sessionId: Int, durationSeconds: Int = 0) {
        if (activeSessionId == sessionId) return
        if (activeSessionId != null) engine.stopSession()
        activeSessionId = sessionId
        startedNanos = monotonicNanos()
        initialSeconds = durationSeconds.coerceAtLeast(0).toLong()
        permission = CameraPermissionState.UNKNOWN
        ThreadDebugLogger.infoUi("MonitoringViewModel.startSession(sessionId=$sessionId)")
        engine.startSession(sessionId)
    }

    fun updatePermission(newPermission: CameraPermissionState) {
        if (permission == newPermission) return
        permission = newPermission
        ThreadDebugLogger.logUi("MonitoringViewModel.updatePermission(permission=$newPermission)")
        engine.updatePermission(newPermission)
    }

    fun attachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) {
        engine.attachCamera(lifecycleOwner, surfaceProvider)
    }

    fun detachCamera(lifecycleOwner: LifecycleOwner, surfaceProvider: Preview.SurfaceProvider) {
        engine.detachCamera(lifecycleOwner, surfaceProvider)
    }

    fun setBalanceBrightness(enabled: Boolean) {
        ThreadDebugLogger.infoUi("MonitoringViewModel.setBalanceBrightness(enabled=$enabled)")
        engine.setBalanceBrightness(enabled)
    }

    fun stopSession() {
        if (activeSessionId == null) return
        ThreadDebugLogger.infoUi("MonitoringViewModel.stopSession(sessionId=$activeSessionId)")
        engine.stopSession()
        activeSessionId = null
        startedNanos = null
    }

    override fun onCleared() {
        engine.close()
        activeSessionId = null
    }
}
