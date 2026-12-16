package com.example.driverguardian.ui.navigation

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material.icons.filled.DirectionsCar
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Notifications
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.example.driverguardian.BuildConfig
import com.example.driverguardian.data.auth.EncryptedTokenStore
import com.example.driverguardian.data.auth.GoogleAuthManager
import com.example.driverguardian.data.auth.SessionManager
import com.example.driverguardian.data.remote.ApiClient
import com.example.driverguardian.data.repository.AuthRepository
import com.example.driverguardian.data.repository.NetworkAuthRepository
import com.example.driverguardian.data.repository.NetworkDriverGuardianRepository
import com.example.driverguardian.data.settings.SharedPreferencesOfflineAlertQueueStorage
import com.example.driverguardian.domain.model.UserProfile
import com.example.driverguardian.ui.auth.AuthUiState
import com.example.driverguardian.ui.auth.AuthViewModel
import com.example.driverguardian.ui.auth.AuthViewModelFactory
import com.example.driverguardian.ui.components.AppSidebar
import com.example.driverguardian.ui.history.TripHistoryViewModel
import com.example.driverguardian.ui.history.TripHistoryViewModelFactory
import com.example.driverguardian.ui.insights.DriverInsightsUiState
import com.example.driverguardian.ui.insights.DriverInsightsViewModel
import com.example.driverguardian.ui.insights.DriverInsightsViewModelFactory
import com.example.driverguardian.ui.monitoring.MonitoringViewModel
import com.example.driverguardian.ui.monitoring.MonitoringViewModelFactory
import com.example.driverguardian.ui.screens.alerts.AlertHistoryScreen
import com.example.driverguardian.ui.screens.analytics.AnalyticsScreen
import com.example.driverguardian.ui.screens.auth.DriverProfileSetupScreen
import com.example.driverguardian.ui.screens.auth.DriverProfileSetupViewModel
import com.example.driverguardian.ui.screens.auth.DriverProfileSetupViewModelFactory
import com.example.driverguardian.ui.screens.auth.LoginScreen
import com.example.driverguardian.ui.screens.driving.ActiveDrivingScreen
import com.example.driverguardian.ui.screens.driving.DangerAlertScreen
import com.example.driverguardian.ui.screens.history.TripDetailScreen
import com.example.driverguardian.ui.screens.history.TripHistoryScreen
import com.example.driverguardian.ui.screens.home.HomeScreen
import com.example.driverguardian.ui.screens.pretrip.PreTripCheckScreen
import com.example.driverguardian.ui.screens.selection.SelectionScreen
import com.example.driverguardian.ui.screens.settings.SettingsScreen
import com.example.driverguardian.ui.screens.summary.TripSummaryScreen
import com.example.driverguardian.ui.screens.system.SystemInfoScreen
import com.example.driverguardian.ui.session.DrivingSessionUiState
import com.example.driverguardian.ui.session.DrivingSessionViewModel
import com.example.driverguardian.ui.session.DrivingSessionViewModelFactory
import kotlinx.coroutines.launch

@Composable
fun DriverGuardianApp() {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()
    val navController = rememberNavController()
    val snackbarHostState = remember { SnackbarHostState() }

    val tokenStore = remember { EncryptedTokenStore(context) }
    val sessionManager = remember { SessionManager(tokenStore) }
    val api = remember { ApiClient.create(BuildConfig.API_BASE_URL, sessionManager) }
    val authRepository = remember { NetworkAuthRepository(api, sessionManager) }
    val authViewModel: AuthViewModel = viewModel(
        factory = remember { AuthViewModelFactory(authRepository) }
    )
    val authUiState by authViewModel.uiState.collectAsStateWithLifecycle()

    val repository = remember { NetworkDriverGuardianRepository(api) }
    val offlineQueueStorage = remember { SharedPreferencesOfflineAlertQueueStorage(context) }
    val alertPrefsStore = remember { com.example.driverguardian.data.settings.AlertPreferencesStore(context) }
    val sessionViewModel: DrivingSessionViewModel = viewModel(
        factory = remember {
            DrivingSessionViewModelFactory(
                repository = repository,
                offlineQueueStorage = offlineQueueStorage,
                alertNotifier = com.example.driverguardian.ai.alert.AndroidAlertNotifier(context),
                alertPreferencesStore = alertPrefsStore,
            )
        }
    )
    val historyViewModel: TripHistoryViewModel = viewModel(
        factory = remember { TripHistoryViewModelFactory(repository) }
    )
    val insightsViewModel: DriverInsightsViewModel = viewModel(
        factory = remember { DriverInsightsViewModelFactory(repository) }
    )
    val monitoringViewModel: MonitoringViewModel = viewModel(
        factory = remember { MonitoringViewModelFactory(context) }
    )

    val sessionUiState by sessionViewModel.uiState.collectAsStateWithLifecycle()
    val rootAlertUiState by sessionViewModel.alertUiState.collectAsStateWithLifecycle()
    val historyUiState by historyViewModel.uiState.collectAsStateWithLifecycle()
    val insightsUiState by insightsViewModel.uiState.collectAsStateWithLifecycle()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route

    val isAuthFlow = currentRoute == Screen.Login.route || currentRoute == Screen.DriverProfileSetup.route
    val isMonitoring = currentRoute == Screen.ActiveDriving.route
    val showSidebar = currentRoute != Screen.DangerAlert.route && !isAuthFlow && !isMonitoring
    val keepScreenOn = isMonitoring || currentRoute == Screen.DangerAlert.route || rootAlertUiState.isAlertActive
    com.example.driverguardian.ui.components.KeepScreenOn(enabled = keepScreenOn)

    val currentUserProfile: UserProfile? = when (val state = authUiState) {
        is AuthUiState.Authenticated -> state.user
        is AuthUiState.UnlinkedDriver -> state.user
        else -> sessionManager.getCurrentUser()
    }

    LaunchedEffect(Unit) {
        sessionManager.getCurrentUser()?.driver?.let { driver ->
            sessionViewModel.setAuthenticatedDriver(driver)
        }
        authViewModel.restoreSession()
    }

    LaunchedEffect(authUiState) {
        when (val state = authUiState) {
            is AuthUiState.Authenticated -> {
                sessionViewModel.setAuthenticatedDriver(state.user.driver)
                if (currentRoute == Screen.Login.route) {
                    navController.navigate(Screen.Home.route) {
                        popUpTo(0) { inclusive = true }
                    }
                } else if (currentRoute == Screen.DriverProfileSetup.route) {
                    if (!navController.popBackStack()) {
                        navController.navigate(Screen.Home.route) {
                            popUpTo(0) { inclusive = true }
                        }
                    }
                }
            }
            is AuthUiState.Unauthenticated -> {
                sessionViewModel.setAuthenticatedDriver(null)
                insightsViewModel.invalidate(clearData = true)
                if (currentRoute != null && currentRoute != Screen.Login.route) {
                    navController.navigate(Screen.Login.route) {
                        popUpTo(0) { inclusive = true }
                    }
                }
            }
            is AuthUiState.UnlinkedDriver -> {
                sessionViewModel.setAuthenticatedDriver(null)
                if (currentRoute == Screen.Login.route) {
                    navController.navigate(Screen.Home.route) {
                        popUpTo(0) { inclusive = true }
                    }
                }
            }
            else -> {}
        }
    }

    Surface(
        modifier = Modifier.fillMaxSize(),
        color = androidx.compose.material3.MaterialTheme.colorScheme.background,
        contentColor = androidx.compose.material3.MaterialTheme.colorScheme.onBackground
    ) {
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxSize()
                .then(if (isMonitoring) Modifier else Modifier.safeDrawingPadding())
        ) {
            val useSidebar = showSidebar && maxWidth >= 720.dp

            Box(modifier = Modifier.fillMaxSize()) {
                Row(modifier = Modifier.fillMaxSize()) {
                    if (useSidebar) {
                        AppSidebar(
                            currentRoute = currentRoute,
                            onNavigate = { route -> navController.safeNavigate(route) },
                            userProfile = currentUserProfile,
                            onLogout = { authViewModel.logout() }
                        )
                    }
                    AppNavHost(
                        navController = navController,
                        snackbarHostState = snackbarHostState,
                        sessionUiState = sessionUiState,
                        sessionViewModel = sessionViewModel,
                        historyViewModel = historyViewModel,
                        historyUiState = historyUiState,
                        insightsViewModel = insightsViewModel,
                        insightsUiState = insightsUiState,
                        monitoringViewModel = monitoringViewModel,
                        authUiState = authUiState,
                        authViewModel = authViewModel,
                        authRepository = authRepository,
                        currentUserProfile = currentUserProfile,
                        startDestination = when {
                            !sessionManager.isAuthenticated() -> Screen.Login.route
                            else -> Screen.Home.route
                        },
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxSize()
                            .padding(
                                start = if (isAuthFlow || isMonitoring) 0.dp else 16.dp,
                                top = if (isAuthFlow || isMonitoring) 0.dp else 16.dp,
                                end = if (isAuthFlow || isMonitoring) 0.dp else 16.dp,
                                bottom = if (isAuthFlow || isMonitoring) 0.dp else if (showSidebar && !useSidebar) 96.dp else 16.dp
                            )
                    )
                }
                if (showSidebar && !useSidebar) {
                    BottomAppNavigation(
                        currentRoute = currentRoute,
                        onNavigate = { route -> navController.safeNavigate(route) },
                        modifier = Modifier.fillMaxSize()
                    )
                }
                SnackbarHost(
                    hostState = snackbarHostState,
                    modifier = Modifier.align(Alignment.BottomCenter)
                )
            }
        }
    }
}

private data class BottomNavItem(
    val label: String,
    val route: String,
    val icon: ImageVector
)

private val bottomNavItems = listOf(
    BottomNavItem("Trang chủ", Screen.Home.route, Icons.Default.Home),
    BottomNavItem("Chuyến đi", Screen.Selection.route, Icons.Default.DirectionsCar),
    BottomNavItem("Lịch sử", Screen.TripHistory.route, Icons.Default.History),
    BottomNavItem("Phân tích", Screen.Analytics.route, Icons.Default.Analytics),
    BottomNavItem("Cảnh báo", Screen.AlertHistory.route, Icons.Default.Notifications),
    BottomNavItem("Cài đặt", Screen.Settings.route, Icons.Default.Settings)
)

@Composable
private fun BottomAppNavigation(
    currentRoute: String?,
    onNavigate: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    Box(modifier = modifier, contentAlignment = Alignment.BottomCenter) {
        NavigationBar(modifier = Modifier.fillMaxWidth()) {
            bottomNavItems.forEach { item ->
                NavigationBarItem(
                    selected = currentRoute == item.route,
                    onClick = { onNavigate(item.route) },
                    icon = { Icon(item.icon, contentDescription = item.label) },
                    label = { Text(item.label, maxLines = 1) }
                )
            }
        }
    }
}

@Composable
private fun AppNavHost(
    navController: NavHostController,
    snackbarHostState: SnackbarHostState,
    sessionUiState: DrivingSessionUiState,
    sessionViewModel: DrivingSessionViewModel,
    historyViewModel: TripHistoryViewModel,
    historyUiState: com.example.driverguardian.ui.history.TripHistoryUiState,
    insightsViewModel: DriverInsightsViewModel,
    insightsUiState: DriverInsightsUiState,
    monitoringViewModel: MonitoringViewModel,
    authUiState: AuthUiState,
    authViewModel: AuthViewModel,
    authRepository: AuthRepository,
    currentUserProfile: UserProfile?,
    startDestination: String,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()
    val googleAuthManager = remember {
        GoogleAuthManager(context, BuildConfig.GOOGLE_SERVER_CLIENT_ID)
    }
    val alertPrefsStore = remember { com.example.driverguardian.data.settings.AlertPreferencesStore(context) }
    val alertUiState by sessionViewModel.alertUiState.collectAsStateWithLifecycle()
    val alertPlaybackStatus by sessionViewModel.alertPlaybackStatus.collectAsStateWithLifecycle()
    val monitoringRuntimeState by monitoringViewModel.runtimeState.collectAsStateWithLifecycle()
    val monitoringDiagnostics by monitoringViewModel.diagnostics.collectAsStateWithLifecycle()

    NavHost(
        navController = navController,
        startDestination = startDestination,
        modifier = modifier
    ) {
        composable(Screen.Login.route) {
            LoginScreen(
                state = authUiState,
                onLoginWithGoogle = {
                    if (BuildConfig.ENABLE_DEMO_BYPASS && BuildConfig.GOOGLE_SERVER_CLIENT_ID.isBlank()) {
                        authViewModel.bypassLogin()
                    } else {
                        coroutineScope.launch {
                            googleAuthManager.signIn(context)
                                .onSuccess { idToken -> authViewModel.loginWithGoogle(idToken) }
                                .onFailure { error ->
                                    if (error is com.example.driverguardian.data.auth.GoogleSignInCancelledException) {
                                        snackbarHostState.showSnackbar(
                                            error.message ?: "Người dùng đã hủy đăng nhập Google."
                                        )
                                    } else {
                                        authViewModel.onGoogleSignInError(
                                            error.message ?: "Đăng nhập Google thất bại."
                                        )
                                    }
                                }
                        }
                    }
                },
                onLogout = { authViewModel.logout() },
                onRetry = { authViewModel.clearError() }
            )
        }
        composable(Screen.DriverProfileSetup.route) {
            val setupViewModel: DriverProfileSetupViewModel = viewModel(
                factory = remember { DriverProfileSetupViewModelFactory(authRepository) }
            )
            val setupUiState by setupViewModel.uiState.collectAsStateWithLifecycle()

            DriverProfileSetupScreen(
                state = setupUiState,
                onFullNameChange = setupViewModel::onFullNameChange,
                onPhoneNumberChange = setupViewModel::onPhoneNumberChange,
                onLicenseNumberChange = setupViewModel::onLicenseNumberChange,
                onSave = {
                    setupViewModel.saveProfile {
                        // Single navigation handled by LaunchedEffect(authUiState) upon AuthState.Authenticated
                    }
                },
                onLogout = {
                    setupViewModel.logout()
                },
                onBack = {
                    navController.popBackStack()
                }
            )
        }
        composable(Screen.Home.route) {
            val driverId = currentUserProfile?.driver?.driverId
            androidx.compose.runtime.LaunchedEffect(driverId) {
                if (driverId != null) {
                    insightsViewModel.load(driverId)
                } else {
                    insightsViewModel.invalidate(clearData = true)
                }
            }
            val driverDisplayName = currentUserProfile?.driver?.fullName
                ?: currentUserProfile?.displayName
                ?: "Tài xế"
            val selectedVehicle = sessionUiState.vehicles.firstOrNull { it.id == sessionUiState.selectedVehicleId }
                ?: sessionUiState.vehicles.firstOrNull()
            val scoredSessions = insightsUiState.sessions.mapNotNull { it.safetyScore }
            val safetyScoreText = if (scoredSessions.isNotEmpty()) {
                "${scoredSessions.average().toInt()}"
            } else {
                "--"
            }
            val totalAlertsText = insightsUiState.sessions.sumOf { it.totalAlerts }.toString()
            val totalSeconds = insightsUiState.sessions.sumOf { it.durationSeconds }
            val drivingTimeText = when {
                totalSeconds >= 3600 -> "${totalSeconds / 3600}h"
                totalSeconds >= 60 -> "${totalSeconds / 60}p"
                totalSeconds > 0 -> "${totalSeconds}s"
                else -> "0p"
            }
            HomeScreen(
                onStartTrip = { navController.safeNavigate(Screen.Selection.route) },
                onHistory = { navController.safeNavigate(Screen.TripHistory.route) },
                onAnalytics = { navController.safeNavigate(Screen.Analytics.route) },
                onPreTrip = { navController.safeNavigate(Screen.PreTripCheck.route) },
                onSettings = { navController.safeNavigate(Screen.Settings.route) },
                driverName = driverDisplayName,
                driverCode = currentUserProfile?.driver?.driverCode,
                vehicleName = selectedVehicle?.name,
                vehiclePlate = selectedVehicle?.plateNumber,
                backendConnected = sessionUiState.loadState is com.example.driverguardian.ui.session.LoadState.Success,
                pendingOfflineCount = alertUiState.pendingOfflineQueue.size,
                safetyScoreText = safetyScoreText,
                totalAlertsText = totalAlertsText,
                drivingTimeText = drivingTimeText,
                onLogout = { authViewModel.logout() }
            )
        }
        composable(Screen.Selection.route) {
            androidx.compose.runtime.LaunchedEffect(Unit) {
                if (BuildConfig.ENABLE_DEMO_BYPASS && BuildConfig.GOOGLE_SERVER_CLIENT_ID.isBlank() &&
                    (sessionUiState.vehicles.isEmpty() || sessionUiState.activeModel == null)
                ) {
                    sessionViewModel.setupBypassPreparation()
                }
            }
            val needsDriverProfile = currentUserProfile?.role == "DRIVER" && currentUserProfile.driver == null
            SelectionScreen(
                state = sessionUiState,
                onSelectDriver = sessionViewModel::selectDriver,
                onSelectVehicle = sessionViewModel::selectVehicle,
                onAddVehicle = sessionViewModel::addVehicle,
                onEditVehicle = sessionViewModel::updateVehicle,
                needsDriverProfile = needsDriverProfile,
                onSetupDriverProfile = { navController.safeNavigate(Screen.DriverProfileSetup.route) },
                onRetry = sessionViewModel::refresh,
                onCancel = { navController.safeNavigate(Screen.Home.route) },
                onContinue = {
                    if (BuildConfig.ENABLE_DEMO_BYPASS && BuildConfig.GOOGLE_SERVER_CLIENT_ID.isBlank()) {
                        sessionViewModel.startBypassSession()
                        navController.safeNavigate(Screen.ActiveDriving.route)
                    } else {
                        navController.safeNavigate(Screen.PreTripCheck.route)
                    }
                }
            )
        }
        composable(Screen.PreTripCheck.route) {
            PreTripCheckScreen(
                state = sessionUiState,
                runtimeState = monitoringRuntimeState,
                diagnostics = monitoringDiagnostics,
                snackbarHostState = snackbarHostState,
                onRetryChecks = sessionViewModel::refresh,
                onStartMonitoring = sessionViewModel::createSession,
                onSessionCreated = {
                    sessionViewModel.consumeSessionSubmission()
                    navController.safeNavigate(Screen.ActiveDriving.route)
                }
            )
        }
        composable(Screen.ActiveDriving.route) {
            ActiveDrivingScreen(
                sessionState = sessionUiState,
                monitoringViewModel = monitoringViewModel,
                snackbarHostState = snackbarHostState,
                alertUiState = alertUiState,
                alertPlaybackStatus = alertPlaybackStatus,
                onMonitoringEvaluation = { status, confidence, durationMs ->
                    sessionViewModel.onMonitoringEvaluation(status, confidence, durationMs)
                },
                onInjectDebugDrowsy = if (BuildConfig.DEBUG) {
                    {
                        sessionViewModel.injectDebugDrowsyAlert()
                    }
                } else null,
                onAcknowledgeAlert = {
                    sessionViewModel.acknowledgeActiveAlert()
                },
                onDismissAlert = {
                    sessionViewModel.stopPersistentAlertHardware()
                    sessionViewModel.consumeAcknowledgement()
                },
                onDangerPersisted = {
                    sessionViewModel.consumeEventSubmission()
                },
                onFinishTrip = {
                    sessionViewModel.flushOfflineEvents()
                    sessionViewModel.finishSession()
                },
                onTripCompleted = {
                    sessionViewModel.consumeCompletion()
                    insightsViewModel.invalidate()
                    navController.safeNavigate(Screen.TripSummary.route)
                }
            )
        }
        composable(Screen.DangerAlert.route) {
            DangerAlertScreen(
                sessionState = sessionUiState,
                alertUiState = alertUiState,
                playbackStatus = alertPlaybackStatus,
                snackbarHostState = snackbarHostState,
                onAcknowledge = {
                    sessionViewModel.acknowledgeActiveAlert()
                },
                onDismiss = {
                    sessionViewModel.stopPersistentAlertHardware()
                    sessionViewModel.consumeAcknowledgement()
                    navController.popBackStack()
                }
            )
        }
        composable(Screen.TripSummary.route) {
            TripSummaryScreen(
                sessionState = sessionUiState,
                snackbarHostState = snackbarHostState,
                onHome = { navController.safeNavigate(Screen.Home.route) },
                onDetail = { id -> navController.safeNavigate(Screen.TripDetail.createRoute(id.toString())) }
            )
        }
        composable(Screen.TripHistory.route) {
            TripHistoryScreen(
                state = historyUiState,
                onLoad = historyViewModel::loadHistory,
                onDetail = { navController.safeNavigate(Screen.TripDetail.createRoute(it.toString())) }
            )
        }
        composable(Screen.TripDetail.route) {
            TripDetailScreen(
                id = it.arguments?.getString("id")?.toIntOrNull(),
                state = historyUiState,
                onLoad = historyViewModel::loadDetail
            )
        }
        composable(Screen.Analytics.route) {
            AnalyticsScreen(
                state = insightsUiState,
                driverId = currentUserProfile?.driver?.driverId,
                onLoad = insightsViewModel::load,
            )
        }
        composable(Screen.AlertHistory.route) {
            AlertHistoryScreen(
                state = insightsUiState,
                driverId = currentUserProfile?.driver?.driverId,
                onLoad = insightsViewModel::load,
            )
        }
        composable(Screen.Settings.route) {
            SettingsScreen(
                preferencesStore = alertPrefsStore,
                userProfile = currentUserProfile,
                onOpenDriverProfileSetup = { navController.safeNavigate(Screen.DriverProfileSetup.route) }
            )
        }
        composable(Screen.SystemInfo.route) {
            SystemInfoScreen(
                sessionState = sessionUiState,
                runtimeState = monitoringRuntimeState,
                diagnostics = monitoringDiagnostics,
                pendingOfflineCount = alertUiState.pendingOfflineQueue.size,
                snackbarHostState = snackbarHostState,
                onRecheck = {
                    sessionViewModel.refresh()
                    sessionViewModel.flushOfflineEvents()
                },
            )
        }
    }
}

private fun NavHostController.safeNavigate(route: String) {
    navigate(route) {
        launchSingleTop = true
    }
}
