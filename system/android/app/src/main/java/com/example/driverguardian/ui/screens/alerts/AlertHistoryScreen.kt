package com.example.driverguardian.ui.screens.alerts

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.example.driverguardian.domain.model.DrowsinessEvent
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.history.formatDateTime
import com.example.driverguardian.ui.insights.DriverInsightsUiState
import com.example.driverguardian.ui.insights.InsightsLoadState
import com.example.driverguardian.ui.theme.DangerRed
import com.example.driverguardian.ui.theme.SafeGreen
import com.example.driverguardian.ui.theme.WarningYellow
import java.util.Locale

private enum class AlertFilter(val label: String) {
    All("Tất cả"), Warning("Cảnh báo nhẹ"), Danger("Nguy hiểm"), Acknowledged("Đã xác nhận")
}

@Composable
fun AlertHistoryScreen(
    state: DriverInsightsUiState,
    driverId: Int?,
    onLoad: (Int?, Boolean) -> Unit,
) {
    var filterName by rememberSaveable { mutableStateOf(AlertFilter.All.name) }
    val filter = AlertFilter.entries.firstOrNull { it.name == filterName } ?: AlertFilter.All
    LaunchedEffect(driverId) { onLoad(driverId, false) }
    val filtered = state.events.filter { event ->
        when (filter) {
            AlertFilter.All -> true
            AlertFilter.Warning -> event.alertLevel == 1
            AlertFilter.Danger -> event.alertLevel >= 2
            AlertFilter.Acknowledged -> event.acknowledged.equals("Y", ignoreCase = true)
        }
    }

    Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Lịch sử cảnh báo của tôi", style = MaterialTheme.typography.headlineMedium)
        Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            AlertFilter.entries.forEach { item ->
                FilterChip(
                    selected = filter == item,
                    onClick = { filterName = item.name },
                    label = { Text(item.label, maxLines = 1) },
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
            InsightsLoadState.Success -> if (filtered.isEmpty()) {
                Text("Không có cảnh báo phù hợp bộ lọc.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            } else {
                LazyColumn(
                    Modifier.fillMaxSize(),
                    contentPadding = androidx.compose.foundation.layout.PaddingValues(bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    items(filtered, key = { it.id }) { AlertCard(it) }
                }
            }
        }
    }
}

@Composable
private fun AlertCard(event: DrowsinessEvent) {
    val acknowledged = event.acknowledged.equals("Y", ignoreCase = true)
    val levelColor = if (event.alertLevel >= 2) DangerRed else WarningYellow
    DashboardCard(title = formatDateTime(event.eventTime), borderColor = levelColor) {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    text = if (event.alertLevel >= 2) "Nguy hiểm" else "Cảnh báo nhẹ",
                    color = levelColor,
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.weight(1f),
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
                Text("Phiên #${event.sessionId}", color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Text(
                "Loại sự kiện: ${event.driverState}. Backend chưa có trường nguồn DEMO/AI.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                Metric("Confidence", event.confidence?.let { "%.1f%%".format(Locale.US, it * 100.0) } ?: "--", Modifier.weight(1f))
                Metric("EAR", event.earValue?.let { "%.3f".format(Locale.US, it) } ?: "--", Modifier.weight(1f))
                Metric("MAR", event.marValue?.let { "%.3f".format(Locale.US, it) } ?: "--", Modifier.weight(1f))
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(
                    if (acknowledged) "Đã xác nhận" else "Chưa xác nhận",
                    color = if (acknowledged) SafeGreen else levelColor,
                    modifier = Modifier.weight(1f),
                )
                Text(event.syncStatus, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun Metric(label: String, value: String, modifier: Modifier = Modifier) {
    Column(modifier.padding(vertical = 2.dp)) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
        Text(value, style = MaterialTheme.typography.bodyLarge, maxLines = 1)
    }
}
