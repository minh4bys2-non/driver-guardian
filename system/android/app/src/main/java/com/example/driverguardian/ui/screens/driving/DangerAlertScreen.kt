package com.example.driverguardian.ui.screens.driving

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.example.driverguardian.ai.alert.ActiveAlertUiState
import com.example.driverguardian.ai.alert.AlertPlaybackStatus
import com.example.driverguardian.ai.alert.AudioPlaybackState
import com.example.driverguardian.ai.alert.VibrationPlaybackState
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.session.AcknowledgementState
import com.example.driverguardian.ui.session.DrivingSessionUiState
import com.example.driverguardian.ui.theme.DangerRed

@Composable
fun DangerAlertScreen(
    sessionState: DrivingSessionUiState,
    alertUiState: ActiveAlertUiState = ActiveAlertUiState(),
    playbackStatus: AlertPlaybackStatus = AlertPlaybackStatus(),
    snackbarHostState: SnackbarHostState,
    onAcknowledge: () -> Unit,
    onDismiss: () -> Unit,
) {
    val persistedEvent = sessionState.lastEvent
    val activeLocalEvent = alertUiState.activeEvent
    val canAck = (persistedEvent != null || activeLocalEvent != null) &&
        sessionState.acknowledgementState != AcknowledgementState.Submitting

    // Block accidental back press from dismissing persistent safety alert without explicit acknowledgement
    BackHandler(enabled = alertUiState.isAlertActive) { }

    LaunchedEffect(sessionState.acknowledgementState, alertUiState.isAlertActive) {
        when (val state = sessionState.acknowledgementState) {
            AcknowledgementState.Success -> if (!alertUiState.isAlertActive) onDismiss()
            is AcknowledgementState.Error -> snackbarHostState.showSnackbar(state.message)
            else -> Unit
        }
    }

    val audioStatusText = when (playbackStatus.audioState) {
        AudioPlaybackState.PLAYING_SIREN -> "Âm thanh: Đang phát còi cảnh báo (chu kỳ #${maxOf(1, playbackStatus.cycleCount)})"
        AudioPlaybackState.PLAYING_VOICE -> "Âm thanh: Đang phát giọng nói tiếng Việt (chu kỳ #${maxOf(1, playbackStatus.cycleCount)})"
        AudioPlaybackState.WAITING_NEXT_CYCLE -> "Âm thanh: Duy trì lặp lại mỗi 10 giây (chu kỳ #${maxOf(1, playbackStatus.cycleCount)})"
        AudioPlaybackState.FALLBACK_TONE -> "Âm thanh: Còi dự phòng đang hoạt động (chu kỳ #${maxOf(1, playbackStatus.cycleCount)})"
        AudioPlaybackState.DISABLED -> "Âm thanh: Đã tắt theo cài đặt người dùng"
        AudioPlaybackState.INTERRUPTED -> "Âm thanh: Tạm ngắt bởi hệ thống (${playbackStatus.lastError ?: "AudioFocus"})"
        AudioPlaybackState.IDLE -> "Âm thanh: Đã dừng"
    }

    val vibrationStatusText = when (playbackStatus.vibrationState) {
        VibrationPlaybackState.VIBRATING -> "Rung: Đang rung lặp liên tục (800ms rung / 400ms nghỉ)"
        VibrationPlaybackState.DISABLED -> "Rung: Đã tắt theo cài đặt người dùng"
        VibrationPlaybackState.UNAVAILABLE -> "Rung: Không khả dụng trên thiết bị"
        VibrationPlaybackState.IDLE -> "Rung: Đã dừng"
    }

    val syncStatusText = when {
        persistedEvent != null -> "Đồng bộ Backend: Đã lưu Event #${persistedEvent.id} • Phiên #${persistedEvent.sessionId}"
        activeLocalEvent != null -> "Đồng bộ Backend: Cảnh báo cục bộ (chờ đồng bộ Offline: ${alertUiState.pendingOfflineQueue.size} sự kiện)"
        else -> "Đồng bộ Backend: Đang xử lý"
    }

    Surface(
        modifier = Modifier
            .fillMaxSize()
            .pointerInput(Unit) { },
        color = MaterialTheme.colorScheme.background,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(MaterialTheme.colorScheme.background)
                .verticalScroll(rememberScrollState())
                .padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(16.dp, Alignment.CenterVertically),
        ) {
        Box(
            modifier = Modifier
                .size(140.dp)
                .background(DangerRed.copy(alpha = 0.2f), CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            Icon(Icons.Default.Warning, contentDescription = null, tint = DangerRed, modifier = Modifier.size(84.dp))
        }
        Text(
            if (alertUiState.isTestEvent) "[DEBUG TEST] PHÁT HIỆN BUỒN NGỦ" else "PHÁT HIỆN BUỒN NGỦ",
            color = DangerRed,
            style = MaterialTheme.typography.headlineMedium,
            textAlign = TextAlign.Center,
        )
        Text(
            "Vui lòng tấp vào nơi an toàn và nghỉ ngơi.",
            color = MaterialTheme.colorScheme.onSurface,
            style = MaterialTheme.typography.titleLarge,
            textAlign = TextAlign.Center,
        )

        DashboardCard("Trạng thái cảnh báo duy trì") {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(audioStatusText, style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurface)
                Text(vibrationStatusText, style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurface)
                Text(syncStatusText, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }

        Button(
            onClick = onAcknowledge,
            enabled = canAck,
            colors = ButtonDefaults.buttonColors(containerColor = DangerRed),
            modifier = Modifier
                .fillMaxWidth(0.95f)
                .height(68.dp),
        ) {
            Text(
                if (sessionState.acknowledgementState == AcknowledgementState.Submitting) {
                    "ĐANG XÁC NHẬN…"
                } else {
                    "XÁC NHẬN CẢNH BÁO"
                },
                style = MaterialTheme.typography.titleMedium,
            )
        }
        Text(
            "Chỉ thao tác khi đã dừng xe an toàn.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodyMedium,
            textAlign = TextAlign.Center,
        )
        }
    }
}
