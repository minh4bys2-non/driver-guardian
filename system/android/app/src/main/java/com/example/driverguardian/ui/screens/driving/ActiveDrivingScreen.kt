package com.example.driverguardian.ui.screens.driving

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.driverguardian.ai.alert.ActiveAlertUiState
import com.example.driverguardian.ai.alert.AlertPlaybackStatus
import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.ai.monitoring.CameraPermissionState
import com.example.driverguardian.ai.monitoring.model.MonitoringDiagnostics
import com.example.driverguardian.ai.monitoring.model.MonitoringRuntimeState
import com.example.driverguardian.ui.monitoring.CameraPreview
import com.example.driverguardian.ui.monitoring.MonitoringDebugPanel
import com.example.driverguardian.ui.monitoring.MonitoringPresentation
import com.example.driverguardian.ui.monitoring.MonitoringViewModel
import com.example.driverguardian.ui.monitoring.MonitoringWindow
import com.example.driverguardian.ui.session.AcknowledgementState
import com.example.driverguardian.ui.session.CompletionState
import com.example.driverguardian.ui.session.DrivingSessionUiState
import com.example.driverguardian.ui.session.EventSubmissionState
import com.example.driverguardian.ui.theme.DriverGuardianTheme
import com.example.driverguardian.ui.theme.SafeGreen
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

@Composable
fun ActiveDrivingScreen(
    sessionState: DrivingSessionUiState,
    monitoringViewModel: MonitoringViewModel,
    snackbarHostState: SnackbarHostState,
    alertUiState: ActiveAlertUiState = ActiveAlertUiState(),
    alertPlaybackStatus: AlertPlaybackStatus = AlertPlaybackStatus(),
    onMonitoringEvaluation: (PipelineStatus, Double?, Int?) -> Unit = { _, _, _ -> },
    onInjectDebugDrowsy: (() -> Unit)? = null,
    onAcknowledgeAlert: () -> Unit = {},
    onDismissAlert: () -> Unit = {},
    onDangerPersisted: () -> Unit,
    onFinishTrip: () -> Unit,
    onTripCompleted: () -> Unit,
) {
    MonitoringWindow()
    val context = LocalContext.current
    val snapshot by monitoringViewModel.snapshot.collectAsStateWithLifecycle()
    val runtimeState by monitoringViewModel.runtimeState.collectAsStateWithLifecycle()
    val diagnostics by monitoringViewModel.diagnostics.collectAsStateWithLifecycle()
    val balanceBrightnessEnabled by monitoringViewModel.balanceBrightnessEnabled.collectAsStateWithLifecycle()
    val presentation = remember(snapshot, runtimeState, diagnostics) {
        MonitoringPresentation.from(snapshot, runtimeState, diagnostics)
    }

    var cameraGranted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED,
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        cameraGranted = granted
        monitoringViewModel.updatePermission(
            if (granted) CameraPermissionState.GRANTED else CameraPermissionState.DENIED,
        )
    }

    LaunchedEffect(sessionState.activeSession?.id, sessionState.activeSession?.status) {
        val session = sessionState.activeSession
        if (session != null && session.status == "ACTIVE") {
            monitoringViewModel.startSession(session.id, session.durationSeconds)
            if (cameraGranted) {
                monitoringViewModel.updatePermission(CameraPermissionState.GRANTED)
            } else {
                permissionLauncher.launch(Manifest.permission.CAMERA)
            }
        } else if (session != null) {
            monitoringViewModel.stopSession()
        }
    }
    LaunchedEffect(snapshot?.windowEvaluation?.evaluatedAtSec) {
        val eval = snapshot?.windowEvaluation ?: return@LaunchedEffect
        onMonitoringEvaluation(
            eval.status,
            eval.fusionSummary?.primaryScore ?: eval.latestNeuralScore,
            snapshot?.physical?.eyeClosureDurationMs?.toInt(),
        )
    }
    LaunchedEffect(sessionState.eventSubmissionState) {
        when (val submission = sessionState.eventSubmissionState) {
            is EventSubmissionState.Success -> onDangerPersisted()
            is EventSubmissionState.Error -> snackbarHostState.showSnackbar(submission.message)
            else -> Unit
        }
    }
    LaunchedEffect(sessionState.completionState) {
        when (val completion = sessionState.completionState) {
            CompletionState.Success -> {
                monitoringViewModel.stopSession()
                onTripCompleted()
            }
            is CompletionState.Error -> snackbarHostState.showSnackbar(completion.message)
            else -> Unit
        }
    }

    var elapsedSeconds by remember(sessionState.activeSession?.id) {
        mutableLongStateOf(sessionState.activeSession?.durationSeconds?.toLong() ?: 0L)
    }
    LaunchedEffect(sessionState.activeSession?.id) {
        while (true) {
            elapsedSeconds = monitoringViewModel.elapsedSeconds()
            delay(1_000)
        }
    }

    val showDangerOverlay = alertUiState.isAlertActive ||
        sessionState.acknowledgementState == AcknowledgementState.Submitting

    LaunchedEffect(sessionState.acknowledgementState, alertUiState.isAlertActive) {
        if (!alertUiState.isAlertActive) {
            when (val ackState = sessionState.acknowledgementState) {
                AcknowledgementState.Success -> onDismissAlert()
                is AcknowledgementState.Error -> {
                    snackbarHostState.showSnackbar(ackState.message)
                    onDismissAlert()
                }
                else -> Unit
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        ActiveDrivingContent(
            driverName = sessionState.activeDriver?.fullName ?: "Không xác định tài xế",
            vehiclePlate = sessionState.activeVehicle?.plateNumber ?: "Không xác định phương tiện",
            sessionLabel = sessionState.activeSession?.let { "Phiên #${it.id} • ${it.status} • ${it.syncStatus}" }
                ?: "Chưa có phiên Backend",
            elapsedSeconds = elapsedSeconds,
            presentation = presentation,
            balanceBrightnessEnabled = balanceBrightnessEnabled,
            onToggleBalanceBrightness = monitoringViewModel::setBalanceBrightness,
            finishEnabled = sessionState.activeSession?.status == "ACTIVE" &&
                sessionState.completionState != CompletionState.Submitting,
            finishSubmitting = sessionState.completionState == CompletionState.Submitting,
            backEnabled = !showDangerOverlay,
            cameraContent = { CameraPreview(monitoringViewModel, Modifier.fillMaxSize()) },
            onInjectDebugDrowsy = onInjectDebugDrowsy,
            onFinishTrip = onFinishTrip,
        )

        // Render DangerAlertScreen as an overlay so CameraX, MediaPipe, ONNX, and 60s FFT
        // stay mounted and uninterrupted across safety alerts and acknowledgements.
        if (showDangerOverlay) {
            DangerAlertScreen(
                sessionState = sessionState,
                alertUiState = alertUiState,
                playbackStatus = alertPlaybackStatus,
                snackbarHostState = snackbarHostState,
                onAcknowledge = onAcknowledgeAlert,
                onDismiss = onDismissAlert,
            )
        }
    }
}

@Composable
private fun ActiveDrivingContent(
    driverName: String,
    vehiclePlate: String,
    sessionLabel: String,
    elapsedSeconds: Long,
    presentation: MonitoringPresentation,
    balanceBrightnessEnabled: Boolean,
    onToggleBalanceBrightness: (Boolean) -> Unit,
    finishEnabled: Boolean,
    finishSubmitting: Boolean,
    backEnabled: Boolean = true,
    cameraContent: @Composable () -> Unit,
    onInjectDebugDrowsy: (() -> Unit)? = null,
    onFinishTrip: () -> Unit,
) {
    var confirmFinish by rememberSaveable { mutableStateOf(false) }
    var showDetails by rememberSaveable { mutableStateOf(false) }

    BackHandler(enabled = backEnabled) {
        if (!finishSubmitting) confirmFinish = true
    }

    if (confirmFinish) {
        AlertDialog(
            onDismissRequest = { confirmFinish = false },
            title = { Text("Kết thúc chuyến đi?") },
            text = { Text("Dừng giám sát và lưu tổng kết chuyến đi hiện tại.") },
            confirmButton = {
                TextButton(
                    enabled = finishEnabled,
                    onClick = {
                        confirmFinish = false
                        onFinishTrip()
                    },
                ) { Text("Kết thúc") }
            },
            dismissButton = {
                TextButton(onClick = { confirmFinish = false }) { Text("Tiếp tục giám sát") }
            },
        )
    }

    if (showDetails) {
        AlertDialog(
            onDismissRequest = { showDetails = false },
            title = { Text("Diagnostics giám sát") },
            text = {
                MonitoringDebugPanel(
                    presentation = presentation,
                    modifier = Modifier.fillMaxWidth().heightIn(max = 560.dp),
                    balanceBrightnessEnabled = balanceBrightnessEnabled,
                    onToggleBalanceBrightness = onToggleBalanceBrightness,
                )
            },
            confirmButton = {
                TextButton(onClick = { showDetails = false }) { Text("Đóng") }
            },
        )
    }

    BoxWithConstraints(
        Modifier
            .fillMaxSize()
            .background(Color.Black)
            .safeDrawingPadding()
            .safeGesturesPadding(),
    ) {
        val landscape = maxWidth > maxHeight
        cameraContent()

        Column(
            Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .background(MaterialTheme.colorScheme.surface.copy(alpha = 0.82f))
                .padding(horizontal = 10.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    "$driverName • $vehiclePlate",
                    modifier = Modifier.weight(1f),
                    style = MaterialTheme.typography.titleSmall,
                    maxLines = 1,
                )
                Text(formatElapsed(elapsedSeconds), fontWeight = FontWeight.Bold)
            }
            FlowRow(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                MetricChip("EAR", presentation.ear)
                MetricChip("MAR", presentation.mar)
                MetricChip("PERCLOS", presentation.perclos)
                MetricChip("STATE", presentation.compactWindowStatus)
            }
            Text(
                presentation.perclosStatus,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
            )
            Text(
                presentation.neuralSummary,
                style = MaterialTheme.typography.bodySmall,
                maxLines = if (landscape) 1 else 2,
            )
            Text(
                "Fusion: ${presentation.primaryFusionSummary}",
                style = MaterialTheme.typography.bodySmall,
                color = if (presentation.isDrowsyPrediction) MaterialTheme.colorScheme.error else SafeGreen,
                maxLines = 1,
            )
        }

        Surface(
            modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth(),
            color = MaterialTheme.colorScheme.surface.copy(alpha = 0.9f),
        ) {
            if (landscape) {
                Row(
                    Modifier.padding(8.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(sessionLabel, modifier = Modifier.weight(1f), maxLines = 1)
                    BrightnessControl(balanceBrightnessEnabled, onToggleBalanceBrightness)
                    TextButton(onClick = { showDetails = true }) { Text("Chi tiết") }
                    if (onInjectDebugDrowsy != null) {
                        TextButton(onClick = onInjectDebugDrowsy) { Text("Test DROWSY") }
                    }
                    FinishButton(finishEnabled, finishSubmitting) { confirmFinish = true }
                }
            } else {
                Column(
                    Modifier.padding(8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(sessionLabel, style = MaterialTheme.typography.bodySmall, maxLines = 1)
                    Row(
                        Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        BrightnessControl(balanceBrightnessEnabled, onToggleBalanceBrightness)
                        TextButton(onClick = { showDetails = true }) { Text("Chi tiết") }
                        if (onInjectDebugDrowsy != null) {
                            TextButton(onClick = onInjectDebugDrowsy) { Text("Test") }
                        }
                        FinishButton(
                            finishEnabled,
                            finishSubmitting,
                            Modifier.weight(1f),
                        ) { confirmFinish = true }
                    }
                }
            }
        }
    }
}

@Composable
private fun MetricChip(label: String, value: String) {
    Surface(
        shape = MaterialTheme.shapes.small,
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.92f),
    ) {
        Text(
            "$label $value",
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
            style = MaterialTheme.typography.labelMedium,
        )
    }
}

@Composable
private fun BrightnessControl(enabled: Boolean, onChange: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("Sáng", style = MaterialTheme.typography.labelMedium)
        Switch(checked = enabled, onCheckedChange = onChange)
    }
}

@Composable
private fun FinishButton(
    enabled: Boolean,
    submitting: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Button(onClick = onClick, enabled = enabled, modifier = modifier) {
        Text(if (submitting) "Đang kết thúc…" else "Kết thúc chuyến")
    }
}

private fun formatElapsed(seconds: Long): String =
    "%02d:%02d:%02d".format(seconds / 3600, seconds / 60 % 60, seconds % 60)

@Preview(widthDp = 1280, heightDp = 720, showBackground = true)
@Composable
private fun ActiveDrivingPreview() {
    DriverGuardianTheme {
        ActiveDrivingContent(
            driverName = "Tài xế",
            vehiclePlate = "51A-000.00",
            sessionLabel = "Phiên demo UI",
            elapsedSeconds = 125,
            presentation = MonitoringPresentation.from(
                null,
                MonitoringRuntimeState(),
                MonitoringDiagnostics(),
            ),
            balanceBrightnessEnabled = false,
            onToggleBalanceBrightness = {},
            finishEnabled = true,
            finishSubmitting = false,
            cameraContent = {},
            onFinishTrip = {},
        )
    }
}
