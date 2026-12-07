package com.example.driverguardian.data.settings

import android.content.Context
import android.content.SharedPreferences

data class AlertSettings(
    val soundEnabled: Boolean = true,
    val volume: Float = 0.8f,
    val vibrationEnabled: Boolean = true,
    val showEarMar: Boolean = true,
    val showConfidence: Boolean = true,
    val autoSync: Boolean = true,
)

class AlertPreferencesStore(context: Context) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(): AlertSettings = AlertSettings(
        soundEnabled = prefs.getBoolean(KEY_SOUND, true),
        volume = prefs.getFloat(KEY_VOLUME, 0.8f).coerceIn(0.1f, 1.0f),
        vibrationEnabled = prefs.getBoolean(KEY_VIBRATION, true),
        showEarMar = prefs.getBoolean(KEY_SHOW_EAR_MAR, true),
        showConfidence = prefs.getBoolean(KEY_SHOW_CONFIDENCE, true),
        autoSync = prefs.getBoolean(KEY_AUTO_SYNC, true),
    )

    fun save(settings: AlertSettings) {
        prefs.edit()
            .putBoolean(KEY_SOUND, settings.soundEnabled)
            .putFloat(KEY_VOLUME, settings.volume.coerceIn(0.1f, 1.0f))
            .putBoolean(KEY_VIBRATION, settings.vibrationEnabled)
            .putBoolean(KEY_SHOW_EAR_MAR, settings.showEarMar)
            .putBoolean(KEY_SHOW_CONFIDENCE, settings.showConfidence)
            .putBoolean(KEY_AUTO_SYNC, settings.autoSync)
            .apply()
    }

    companion object {
        private const val PREFS_NAME = "driver_guardian_alert_settings"
        private const val KEY_SOUND = "sound_enabled"
        private const val KEY_VOLUME = "volume"
        private const val KEY_VIBRATION = "vibration_enabled"
        private const val KEY_SHOW_EAR_MAR = "show_ear_mar"
        private const val KEY_SHOW_CONFIDENCE = "show_confidence"
        private const val KEY_AUTO_SYNC = "auto_sync"
    }
}
