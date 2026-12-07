package com.example.driverguardian.ai.monitoring.model

enum class CameraRuntimeState { IDLE, PERMISSION_REQUIRED, STARTING, AVAILABLE, UNAVAILABLE, ERROR }
enum class FaceRuntimeState { IDLE, INITIALIZING, NO_FACE, FACE_DETECTED, ERROR }
enum class SensorRuntimeState { IDLE, CALIBRATING, AVAILABLE, UNAVAILABLE, ERROR }
enum class NeuralRuntimeState { NOT_INITIALIZED, LOADING, READY, TIMEOUT, ERROR, UNAVAILABLE }

data class MonitoringRuntimeState(
    val camera: CameraRuntimeState = CameraRuntimeState.IDLE,
    val face: FaceRuntimeState = FaceRuntimeState.IDLE,
    val sensor: SensorRuntimeState = SensorRuntimeState.IDLE,
    val neural: NeuralRuntimeState = NeuralRuntimeState.NOT_INITIALIZED,
    val message: String? = null,
)
