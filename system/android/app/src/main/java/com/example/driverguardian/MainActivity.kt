package com.example.driverguardian

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import com.example.driverguardian.ai.monitoring.camera.OpenCvInitializer
import com.example.driverguardian.ui.navigation.DriverGuardianApp
import com.example.driverguardian.ui.theme.DriverGuardianTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        OpenCvInitializer.ensureInitialized()
        androidx.core.view.WindowCompat.setDecorFitsSystemWindows(window, false)
        setContent {
            DriverGuardianTheme {
                DriverGuardianApp()
            }
        }
    }
}
