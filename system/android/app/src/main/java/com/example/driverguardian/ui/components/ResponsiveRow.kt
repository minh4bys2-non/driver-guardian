package com.example.driverguardian.ui.components

import androidx.compose.foundation.layout.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp

/** Use available pane width (after navigation/insets), rather than device orientation. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResponsiveRow(
    modifier: Modifier = Modifier,
    horizontalArrangement: Arrangement.Horizontal = Arrangement.spacedBy(12.dp),
    content: @Composable FlowRowScope.() -> Unit,
) {
    BoxWithConstraints(modifier.fillMaxWidth()) {
        FlowRow(
            Modifier.fillMaxWidth(),
            horizontalArrangement = horizontalArrangement,
            verticalArrangement = Arrangement.spacedBy(12.dp),
            maxItemsInEachRow = if (maxWidth < 600.dp) 1 else if (maxWidth < 1000.dp) 2 else 4,
            content = content,
        )
    }
}

