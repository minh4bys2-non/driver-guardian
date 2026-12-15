@file:OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)

package com.example.driverguardian.ui.screens.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.example.driverguardian.data.settings.AlertPreferencesStore
import com.example.driverguardian.data.settings.AlertSettings
import com.example.driverguardian.domain.model.UserProfile
import com.example.driverguardian.ui.components.DashboardCard
import com.example.driverguardian.ui.components.ResponsiveRow

@Composable
fun SettingsScreen(
    preferencesStore: AlertPreferencesStore? = null,
    userProfile: UserProfile? = null,
    onOpenDriverProfileSetup: (() -> Unit)? = null,
) {
    var settings by remember { mutableStateOf(preferencesStore?.load() ?: AlertSettings()) }

    fun update(transform: (AlertSettings) -> AlertSettings) {
        val next = transform(settings)
        settings = next
        preferencesStore?.save(next)
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text("Cài đặt", style = MaterialTheme.typography.headlineMedium)
        if (userProfile != null) {
            DashboardCard("Hồ sơ tài xế", modifier = Modifier.fillMaxWidth()) {
                val driver = userProfile.driver
                if (driver != null) {
                    Text(
                        "Tài xế: ${driver.fullName} (${driver.driverCode})",
                        style = MaterialTheme.typography.bodyLarge,
                    )
                    Text(
                        "Email: ${userProfile.email}",
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                } else {
                    Text(
                        "Tài khoản ${userProfile.email} chưa hoàn thiện hồ sơ tài xế (SĐT, GPLX).",
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (onOpenDriverProfileSetup != null) {
                        Spacer(Modifier.height(8.dp))
                        Button(onClick = onOpenDriverProfileSetup) {
                            Text("Hoàn thiện hồ sơ tài xế")
                        }
                    }
                }
            }
        }
        ResponsiveRow(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            DashboardCard("Cảnh báo (Đã lưu cục bộ)", modifier = Modifier.weight(1f)) {
                SettingSwitch("Bật âm thanh cảnh báo", settings.soundEnabled) { v -> update { it.copy(soundEnabled = v) } }
                Text("Âm lượng cảnh báo: ${(settings.volume * 100).toInt()}%", color = MaterialTheme.colorScheme.onSurfaceVariant)
                Slider(value = settings.volume, valueRange = 0.1f..1.0f, onValueChange = { v -> update { it.copy(volume = v) } })
                SettingSwitch("Bật rung cảnh báo", settings.vibrationEnabled) { v -> update { it.copy(vibrationEnabled = v) } }
            }
            DashboardCard("Giám sát & Đồng bộ", modifier = Modifier.weight(1f)) {
                SettingSwitch("Hiển thị EAR/MAR", settings.showEarMar) { v -> update { it.copy(showEarMar = v) } }
                SettingSwitch("Hiển thị điểm AI", settings.showConfidence) { v -> update { it.copy(showConfidence = v) } }
                SettingSwitch("Tự động đồng bộ sự kiện", settings.autoSync) { v -> update { it.copy(autoSync = v) } }
                Spacer(Modifier.height(8.dp))
                Text(
                    "Khung hình camera chỉ xử lý on-device (không lưu ảnh/video).",
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun SettingSwitch(label: String, checked: Boolean, onCheckedChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().heightIn(min = 54.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, modifier = Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
