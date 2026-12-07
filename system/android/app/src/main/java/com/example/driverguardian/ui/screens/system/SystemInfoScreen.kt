package com.example.driverguardian.ui.screens.system

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.example.driverguardian.BuildConfig
import com.example.driverguardian.ai.monitoring.model.MonitoringDiagnostics
import com.example.driverguardian.ai.monitoring.model.MonitoringRuntimeState
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.components.MetricCard
import com.example.driverguardian.ui.session.DrivingSessionUiState
import com.example.driverguardian.ui.session.LoadState
import com.example.driverguardian.ui.theme.SafeGreen
import com.example.driverguardian.ui.theme.WarningYellow
import kotlinx.coroutines.launch

@Composable
fun SystemInfoScreen(
    sessionState: DrivingSessionUiState = DrivingSessionUiState(),
    runtimeState: MonitoringRuntimeState = MonitoringRuntimeState(),
    diagnostics: MonitoringDiagnostics = MonitoringDiagnostics(),
    pendingOfflineCount: Int = 0,
    snackbarHostState: SnackbarHostState,
    onRecheck: () -> Unit = {},
) {
    val scope = rememberCoroutineScope()
    val latencyLabel = diagnostics.onnxInferenceMs?.let { String.format(java.util.Locale.US, "%.1f ms", it) } ?: "Chưa đo"
    val backendLabel = when (val ls = sessionState.loadState) {
        LoadState.Success -> "Đã kết nối (${BuildConfig.API_BASE_URL})"
        LoadState.Loading -> "Đang kết nối..."
        is LoadState.Empty -> "Trống: ${ls.message}"
        is LoadState.Error -> "Lỗi: ${ls.message}"
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text("Thông tin hệ thống", style = MaterialTheme.typography.headlineMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            MetricCard("Phiên bản", BuildConfig.VERSION_NAME, Modifier.weight(1f), SafeGreen)
            MetricCard("Trạng thái AI", runtimeState.neural.name, Modifier.weight(1f))
            MetricCard("Chờ đồng bộ", pendingOfflineCount.toString(), Modifier.weight(1f), if (pendingOfflineCount > 0) WarningYellow else SafeGreen)
            MetricCard("ONNX Latency", latencyLabel, Modifier.weight(1f))
        }
        DashboardCard("Trạng thái thực tế") {
            listOf(
                "Camera: ${runtimeState.camera.name}",
                "Face Landmarker: ${runtimeState.face.name} (${diagnostics.activeDelegate ?: "chưa khởi tạo"})",
                "Model ONNX: ${diagnostics.onnxModelVariant ?: "Chưa tải (Lazy)"}",
                "Lỗi ONNX gần nhất: ${diagnostics.onnxErrorMessage ?: "Không có"}",
                "FastAPI Backend: $backendLabel",
                "Chế độ Demo Bypass: ${if (BuildConfig.ENABLE_DEMO_BYPASS) "DEBUG ONLY" else "TẮT (RELEASE)"}",
            ).forEach {
                Text(it, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        Button(
            onClick = {
                onRecheck()
                scope.launch { snackbarHostState.showSnackbar("Đã làm mới trạng thái Backend & hàng đợi đồng bộ") }
            },
            modifier = Modifier.height(56.dp),
        ) { Text("Kiểm tra & Đồng bộ lại") }
    }
}
