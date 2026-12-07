package com.example.driverguardian.ui.monitoring

import androidx.camera.view.PreviewView
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LocalLifecycleOwner

@Composable
fun CameraPreview(
    viewModel: MonitoringViewModel,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember(context) {
        PreviewView(context).apply {
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
    }

    DisposableEffect(previewView, lifecycleOwner, viewModel) {
        viewModel.attachCamera(lifecycleOwner, previewView.surfaceProvider)
        onDispose {
            viewModel.detachCamera(lifecycleOwner, previewView.surfaceProvider)
        }
    }

    AndroidView(factory = { previewView }, modifier = modifier)
}
