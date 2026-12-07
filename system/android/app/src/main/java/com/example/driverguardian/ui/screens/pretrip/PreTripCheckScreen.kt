@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package com.example.driverguardian.ui.screens.pretrip

import android.Manifest
import android.content.pm.PackageManager
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.example.driverguardian.ai.monitoring.model.MonitoringDiagnostics
import com.example.driverguardian.ai.monitoring.model.MonitoringRuntimeState
import com.example.driverguardian.ai.monitoring.model.NeuralRuntimeState
import com.example.driverguardian.ai.neural.NeuralBranchConfig
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.components.ResponsiveRow
import com.example.driverguardian.ui.session.DrivingSessionUiState
import com.example.driverguardian.ui.session.LoadState
import com.example.driverguardian.ui.session.SessionSubmissionState
import com.example.driverguardian.ui.theme.SafeGreen
import com.example.driverguardian.ui.theme.WarningYellow

private data class RealSystemCheckItem(
    val name: String,
    val status: String,
    val description: String,
    val warning: Boolean = false,
)

@Composable
fun PreTripCheckScreen(
    state: DrivingSessionUiState,
    runtimeState: MonitoringRuntimeState = MonitoringRuntimeState(),
    diagnostics: MonitoringDiagnostics = MonitoringDiagnostics(),
    snackbarHostState: SnackbarHostState,
    onRetryChecks: () -> Unit = {},
    onStartMonitoring: () -> Unit,
    onSessionCreated: () -> Unit,
) {
    val context = LocalContext.current
    val cameraPermissionGranted = ContextCompat.checkSelfPermission(
        context,
        Manifest.permission.CAMERA,
    ) == PackageManager.PERMISSION_GRANTED
    val fp32AssetPresent = runCatching {
        context.assets.open(NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH).use { true }
    }.getOrDefault(false)

    val realChecks = buildList {
        add(
            RealSystemCheckItem(
                name = "Quyền Camera",
                status = if (cameraPermissionGranted) "Sẵn sàng" else "Chưa cấp quyền",
                description = if (cameraPermissionGranted) "Ứng dụng đã có quyền truy cập CameraX" else "Sẽ yêu cầu quyền khi vào màn hình giám sát",
                warning = !cameraPermissionGranted,
            ),
        )
        add(
            RealSystemCheckItem(
                name = "Model ONNX FP32 On-Device",
                status = when {
                    runtimeState.neural == NeuralRuntimeState.READY -> "Đang hoạt động"
                    runtimeState.neural == NeuralRuntimeState.LOADING -> "Đang tải"
                    runtimeState.neural == NeuralRuntimeState.TIMEOUT -> "Quá thời gian"
                    runtimeState.neural == NeuralRuntimeState.UNAVAILABLE -> "Không khả dụng"
                    runtimeState.neural == NeuralRuntimeState.ERROR -> "Lỗi"
                    fp32AssetPresent -> "Sẵn sàng (Lazy)"
                    else -> "Thiếu file"
                },
                description = diagnostics.onnxErrorMessage
                    ?: if (fp32AssetPresent) "${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH} (CPU EP)" else "Không tìm thấy model trong assets",
                warning = !fp32AssetPresent ||
                    runtimeState.neural == NeuralRuntimeState.ERROR ||
                    runtimeState.neural == NeuralRuntimeState.TIMEOUT ||
                    runtimeState.neural == NeuralRuntimeState.UNAVAILABLE,
            ),
        )
        add(
            when (val loadState = state.loadState) {
                LoadState.Success -> RealSystemCheckItem("Kết nối FastAPI", "Sẵn sàng", "Reference data đã tải từ backend")
                LoadState.Loading -> RealSystemCheckItem("Kết nối FastAPI", "Đang tải", "Đang chờ phản hồi backend", warning = true)
                is LoadState.Empty -> RealSystemCheckItem("Kết nối FastAPI", "Thiếu dữ liệu", loadState.message, warning = true)
                is LoadState.Error -> RealSystemCheckItem("Kết nối FastAPI", "Lỗi", loadState.message, warning = true)
            },
        )
        add(
            state.activeModel?.let {
                RealSystemCheckItem("Mô hình Backend", "Active", "${it.versionName} • ID ${it.id}")
            } ?: RealSystemCheckItem("Mô hình Backend", "Không khả dụng", "Backend chưa trả active model", warning = true),
        )
    }

    LaunchedEffect(state.sessionSubmissionState) {
        when (val submission = state.sessionSubmissionState) {
            SessionSubmissionState.Success -> onSessionCreated()
            is SessionSubmissionState.Error -> snackbarHostState.showSnackbar(submission.message)
            else -> Unit
        }
    }

    Column(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(16.dp)) {
        Text("Kiểm tra hệ thống trước chuyến đi", style = MaterialTheme.typography.headlineMedium)
        ResponsiveRow(
            modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            DashboardCard("Kiểm tra thực tế", modifier = Modifier.weight(1.35f)) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    realChecks.forEach { CheckRow(it) }
                }
            }
            DashboardCard("Tài xế & Phương tiện", modifier = Modifier.weight(1f), borderColor = WarningYellow) {
                Text(
                    "Tài xế: ${state.selectedDriver?.fullName ?: "Chưa chọn"}\n" +
                        "Phương tiện: ${state.selectedVehicle?.plateNumber ?: "Chưa chọn"}\n" +
                        "Model Backend: ${state.activeModel?.versionName ?: "Không khả dụng"}\n" +
                        "Model Edge: ${NeuralBranchConfig.DEFAULT_PRIMARY_MODEL_ASSET_PATH}",
                    style = MaterialTheme.typography.titleMedium,
                )
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            OutlinedButton(
                onClick = onRetryChecks,
                modifier = Modifier.weight(1f).height(56.dp),
            ) {
                Icon(Icons.Default.Refresh, contentDescription = null)
                Text("  Kiểm tra lại")
            }
            Button(
                onClick = onStartMonitoring,
                enabled = state.canContinue && state.sessionSubmissionState != SessionSubmissionState.Submitting,
                modifier = Modifier.weight(1f).height(56.dp),
            ) {
                Text(if (state.sessionSubmissionState == SessionSubmissionState.Submitting) "Đang tạo phiên…" else "Bắt đầu giám sát")
            }
        }
    }
}

@Composable
private fun CheckRow(item: RealSystemCheckItem) {
    Row(
        modifier = Modifier.fillMaxWidth().heightIn(min = 66.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Row(modifier = Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Icon(
                if (item.warning) Icons.Default.Warning else Icons.Default.CheckCircle,
                contentDescription = null,
                tint = if (item.warning) WarningYellow else SafeGreen,
            )
            Column {
                Text(item.name, style = MaterialTheme.typography.titleMedium)
                Text(item.description, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium)
            }
        }
        Text(item.status, color = if (item.warning) WarningYellow else SafeGreen, style = MaterialTheme.typography.labelLarge)
    }
}
