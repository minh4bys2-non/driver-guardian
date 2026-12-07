package com.example.driverguardian.ui.screens.analytics

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.example.driverguardian.domain.model.DrowsinessEvent
import com.example.driverguardian.domain.model.TripSession
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.components.MetricCard
import com.example.driverguardian.ui.components.ResponsiveRow
import com.example.driverguardian.ui.history.formatDuration
import com.example.driverguardian.ui.insights.DriverInsightsUiState
import com.example.driverguardian.ui.insights.InsightsLoadState
import com.example.driverguardian.ui.theme.SafeGreen
import com.example.driverguardian.ui.theme.WarningYellow
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneId

private enum class AnalyticsPeriod(val label: String, val days: Long?) {
    Week("7 ngày", 7), Month("30 ngày", 30), All("Tất cả", null)
}

@Composable
fun AnalyticsScreen(
    state: DriverInsightsUiState,
    driverId: Int?,
    onLoad: (Int?, Boolean) -> Unit,
) {
    var periodName by rememberSaveable { mutableStateOf(AnalyticsPeriod.Month.name) }
    val period = AnalyticsPeriod.entries.firstOrNull { it.name == periodName } ?: AnalyticsPeriod.Month
    LaunchedEffect(driverId) { onLoad(driverId, false) }
    val cutoff = period.days?.let { System.currentTimeMillis() - it * 86_400_000L }
    val sessions = state.sessions.filter { cutoff == null || parseEpochMillis(it.startTime)?.let { time -> time >= cutoff } == true }
    val sessionIds = sessions.mapTo(hashSetOf()) { it.id }
    val events = state.events.filter { it.sessionId in sessionIds }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Text("Phân tích chuyến đi", style = MaterialTheme.typography.headlineMedium)
        Text(
            "Tổng hợp từ lịch sử chuyến đi và sự kiện đã lưu trên Backend.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        ResponsiveRow {
            AnalyticsPeriod.entries.forEach { item ->
                FilterChip(
                    selected = period == item,
                    onClick = { periodName = item.name },
                    label = { Text(item.label) },
                )
            }
        }
        when (val load = state.loadState) {
            InsightsLoadState.Idle, InsightsLoadState.Loading -> CircularProgressIndicator()
            is InsightsLoadState.Error -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(load.message, color = MaterialTheme.colorScheme.error)
                Button(onClick = { onLoad(driverId, true) }) { Text("Thử lại") }
            }
            is InsightsLoadState.Empty -> Text(load.message, color = MaterialTheme.colorScheme.onSurfaceVariant)
            InsightsLoadState.Success -> AnalyticsContent(sessions, events)
        }
    }
}

@Composable
private fun AnalyticsContent(sessions: List<TripSession>, events: List<DrowsinessEvent>) {
    if (sessions.isEmpty()) {
        Text("Chưa có dữ liệu trong khoảng thời gian đã chọn.", color = MaterialTheme.colorScheme.onSurfaceVariant)
        return
    }
    val acknowledged = events.count { it.acknowledged.equals("Y", ignoreCase = true) }
    ResponsiveRow {
        MetricCard("Số chuyến", sessions.size.toString(), Modifier.weight(1f), SafeGreen)
        MetricCard("Thời gian lái", formatDuration(sessions.sumOf { it.durationSeconds }), Modifier.weight(1f), SafeGreen)
        MetricCard("Sự kiện đã lưu", events.size.toString(), Modifier.weight(1f), WarningYellow)
        MetricCard("Đã xác nhận", "$acknowledged / ${events.size}", Modifier.weight(1f))
    }
    DashboardCard("Phân bố mức cảnh báo", Modifier.fillMaxWidth()) {
        Text("Cảnh báo nhẹ: ${events.count { it.alertLevel == 1 }}")
        Text("Nguy hiểm: ${events.count { it.alertLevel >= 2 }}")
        Text("Chưa xác nhận: ${events.size - acknowledged}")
    }
    DashboardCard("Nguồn dữ liệu", Modifier.fillMaxWidth()) {
        Text("Chuyến đi: GET /sessions")
        Text("Sự kiện: GET /sessions/{sessionId}/events")
        Text(
            "Backend chưa có trường phân biệt sự kiện DEMO và AI; ứng dụng không suy diễn nguồn.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            "Các biểu đồ độ chính xác, xác suất và điểm an toàn được ẩn vì chưa có dữ liệu thật phù hợp.",
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

private fun parseEpochMillis(value: String): Long? = runCatching {
    OffsetDateTime.parse(value).toInstant().toEpochMilli()
}.recoverCatching {
    LocalDateTime.parse(value).atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
}.getOrNull()
