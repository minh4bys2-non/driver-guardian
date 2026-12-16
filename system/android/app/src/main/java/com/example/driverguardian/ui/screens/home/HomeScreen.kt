package com.example.driverguardian.ui.screens.home

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudDone
import androidx.compose.material.icons.filled.Person
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.components.MetricCard
import com.example.driverguardian.ui.components.PrimaryActionButton
import com.example.driverguardian.ui.components.StatusIndicator
import com.example.driverguardian.ui.mock.MockData
import com.example.driverguardian.ui.theme.AccentBlue
import com.example.driverguardian.ui.theme.DriverGuardianTheme
import com.example.driverguardian.ui.theme.SafeGreen
import com.example.driverguardian.ui.theme.WarningYellow

@Composable
fun HomeScreen(
    onStartTrip: () -> Unit,
    onHistory: () -> Unit,
    onAnalytics: () -> Unit,
    onPreTrip: () -> Unit,
    onSettings: () -> Unit,
    driverName: String = "Tài xế",
    driverCode: String? = null,
    vehicleName: String? = null,
    vehiclePlate: String? = null,
    backendConnected: Boolean = false,
    pendingOfflineCount: Int = 0,
    safetyScoreText: String = "--",
    totalAlertsText: String = "0",
    drivingTimeText: String = "0p",
    onLogout: (() -> Unit)? = null
) {
    BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
        val compact = maxWidth < 900.dp

        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(18.dp)
        ) {
            if (compact) {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    HeaderText(driverName)
                    PrimaryActionButton(
                        text = "Bắt đầu chuyến đi",
                        onClick = onStartTrip,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    HeaderText(driverName, modifier = Modifier.weight(1f))
                    Spacer(modifier = Modifier.width(16.dp))
                    PrimaryActionButton(
                        text = "Bắt đầu chuyến đi",
                        onClick = onStartTrip,
                        modifier = Modifier.widthIn(min = 220.dp, max = 340.dp)
                    )
                }
            }

            if (compact) {
                Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    DriverCard(driverName, driverCode, onLogout, Modifier.fillMaxWidth())
                    VehicleCard(vehicleName, vehiclePlate, onStartTrip, Modifier.fillMaxWidth())
                }
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                    DriverCard(driverName, driverCode, onLogout, Modifier.weight(1f))
                    VehicleCard(vehicleName, vehiclePlate, onStartTrip, Modifier.weight(1f))
                }
            }

            if (compact) {
                Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    SystemStatusCard(
                        backendConnected = backendConnected,
                        pendingOfflineCount = pendingOfflineCount,
                        modifier = Modifier.fillMaxWidth()
                    )
                    QuickStatsCard(
                        safetyScoreText = safetyScoreText,
                        totalAlertsText = totalAlertsText,
                        drivingTimeText = drivingTimeText,
                        modifier = Modifier.fillMaxWidth()
                    )
                }
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                    SystemStatusCard(
                        backendConnected = backendConnected,
                        pendingOfflineCount = pendingOfflineCount,
                        modifier = Modifier.weight(1.2f)
                    )
                    QuickStatsCard(
                        safetyScoreText = safetyScoreText,
                        totalAlertsText = totalAlertsText,
                        drivingTimeText = drivingTimeText,
                        modifier = Modifier.weight(1f)
                    )
                }
            }

            if (compact) {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Button(onClick = onHistory, modifier = Modifier.fillMaxWidth().height(54.dp)) { Text("Xem lịch sử") }
                    Button(onClick = onAnalytics, modifier = Modifier.fillMaxWidth().height(54.dp)) { Text("Xem phân tích") }
                    Button(onClick = onPreTrip, modifier = Modifier.fillMaxWidth().height(54.dp)) { Text("Kiểm tra hệ thống") }
                    Button(onClick = onSettings, modifier = Modifier.fillMaxWidth().height(54.dp)) { Text("Cài đặt cảnh báo") }
                }
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Button(onClick = onHistory, modifier = Modifier.weight(1f).height(54.dp)) { Text("Xem lịch sử") }
                    Button(onClick = onAnalytics, modifier = Modifier.weight(1f).height(54.dp)) { Text("Xem phân tích") }
                    Button(onClick = onPreTrip, modifier = Modifier.weight(1f).height(54.dp)) { Text("Kiểm tra hệ thống") }
                    Button(onClick = onSettings, modifier = Modifier.weight(1f).height(54.dp)) { Text("Cài đặt") }
                }
            }
        }
    }
}

@Composable
private fun HeaderText(driverName: String, modifier: Modifier = Modifier) {
    Column(modifier = modifier) {
        Text("Xin chào, $driverName", style = MaterialTheme.typography.headlineLarge)
        Text("Sẵn sàng cho chuyến đi an toàn", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.titleMedium)
    }
}

@Composable
private fun DriverCard(
    driverName: String,
    driverCode: String?,
    onLogout: (() -> Unit)?,
    modifier: Modifier = Modifier
) {
    DashboardCard("Hồ sơ tài xế", modifier = modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier
                    .size(72.dp)
                    .clip(CircleShape)
                    .background(MaterialTheme.colorScheme.surfaceVariant),
                contentAlignment = Alignment.Center
            ) {
                Icon(Icons.Default.Person, contentDescription = null, tint = SafeGreen, modifier = Modifier.size(38.dp))
            }
            Column(modifier = Modifier.padding(start = 16.dp).weight(1f)) {
                Text(driverName, style = MaterialTheme.typography.titleLarge)
                Text(
                    if (driverCode != null) "Mã TX: $driverCode" else "Chưa gán mã tài xế",
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Spacer(Modifier.height(8.dp))
                StatusIndicator("Đang hoạt động", color = SafeGreen)
            }
            if (onLogout != null) {
                OutlinedButton(onClick = onLogout) { Text("Đăng xuất") }
            } else {
                OutlinedButton(onClick = {}, enabled = false) { Text("Cá nhân") }
            }
        }
    }
}

@Composable
private fun VehicleCard(
    vehicleName: String?,
    vehiclePlate: String?,
    onStartTrip: () -> Unit,
    modifier: Modifier = Modifier
) {
    DashboardCard("Phương tiện", modifier = modifier) {
        if (vehiclePlate != null) {
            Text(vehicleName ?: vehiclePlate, style = MaterialTheme.typography.titleLarge)
            Text("Biển số: $vehiclePlate", color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(10.dp))
            OutlinedButton(onClick = onStartTrip) { Text("Đổi xe") }
        } else {
            Text("Chưa chọn phương tiện", style = MaterialTheme.typography.titleMedium)
            Text("Chọn hoặc thêm phương tiện cho chuyến đi", color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(10.dp))
            OutlinedButton(onClick = onStartTrip) { Text("Chọn phương tiện") }
        }
    }
}

@Composable
private fun SystemStatusCard(
    backendConnected: Boolean,
    pendingOfflineCount: Int,
    modifier: Modifier = Modifier
) {
    DashboardCard("Trạng thái hệ thống", modifier = modifier) {
        SystemRow("Camera", "Sẵn sàng", SafeGreen)
        SystemRow("Module AI", "ONNX FP32", SafeGreen)
        SystemRow(
            "Kết nối máy chủ",
            if (backendConnected) "Đã kết nối" else "Chưa kết nối",
            if (backendConnected) SafeGreen else WarningYellow
        )
        SystemRow(
            "Dữ liệu chờ đồng bộ",
            "$pendingOfflineCount sự kiện",
            if (pendingOfflineCount == 0) SafeGreen else WarningYellow
        )
    }
}

@Composable
private fun QuickStatsCard(
    safetyScoreText: String,
    totalAlertsText: String,
    drivingTimeText: String,
    modifier: Modifier = Modifier
) {
    DashboardCard("Chỉ số an toàn", modifier = modifier) {
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            MetricCard(label = "Điểm an toàn", value = safetyScoreText, modifier = Modifier.weight(1f), valueColor = SafeGreen)
            MetricCard(label = "Tổng cảnh báo", value = totalAlertsText, modifier = Modifier.weight(1f), valueColor = AccentBlue)
            MetricCard(label = "Thời gian lái", value = drivingTimeText, modifier = Modifier.weight(1f), valueColor = MaterialTheme.colorScheme.primary)
        }
    }
}

@Composable
private fun SystemRow(label: String, status: String, color: androidx.compose.ui.graphics.Color) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(label, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.CheckCircle, contentDescription = null, tint = color, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text(status, color = color)
        }
    }
}

@Preview(showBackground = true, widthDp = 1000)
@Composable
private fun HomeScreenPreview() {
    DriverGuardianTheme {
        HomeScreen({}, {}, {}, {}, {})
    }
}
