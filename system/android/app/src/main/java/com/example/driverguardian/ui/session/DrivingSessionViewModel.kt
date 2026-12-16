package com.example.driverguardian.ui.session

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.driverguardian.BuildConfig
import com.example.driverguardian.ai.alert.ActiveAlertUiState
import com.example.driverguardian.ai.alert.AlertNotifier
import com.example.driverguardian.ai.alert.AlertPlaybackStatus
import com.example.driverguardian.ai.alert.DrowsinessAlertCoordinator
import com.example.driverguardian.ai.alert.PendingDrowsinessEvent
import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.data.repository.DriverGuardianRepository
import com.example.driverguardian.data.repository.RepositoryResult
import com.example.driverguardian.data.settings.AlertPreferencesStore
import com.example.driverguardian.data.settings.AlertSettings
import com.example.driverguardian.data.settings.OfflineAlertQueueStorage
import com.example.driverguardian.domain.model.DriverSummary
import com.example.driverguardian.domain.model.DrivingSession
import com.example.driverguardian.domain.model.ModelVersion
import com.example.driverguardian.domain.model.Vehicle
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

class DrivingSessionViewModel(
    private val repository: DriverGuardianRepository,
    offlineQueueStorage: OfflineAlertQueueStorage? = null,
    private val alertNotifier: AlertNotifier? = null,
    private val alertPreferencesStore: AlertPreferencesStore? = null,
) : ViewModel() {
    private val mutableUiState = MutableStateFlow(DrivingSessionUiState())
    val uiState: StateFlow<DrivingSessionUiState> = mutableUiState.asStateFlow()
    val alertCoordinator: DrowsinessAlertCoordinator = DrowsinessAlertCoordinator(storage = offlineQueueStorage)
    val alertUiState: StateFlow<ActiveAlertUiState> = alertCoordinator.state
    private val fallbackPlaybackStatus = MutableStateFlow(AlertPlaybackStatus())
    val alertPlaybackStatus: StateFlow<AlertPlaybackStatus> = alertNotifier?.playbackStatus ?: fallbackPlaybackStatus
    private var currentAuthDriver: DriverSummary? = null

    init {
        refresh()
    }

    fun setAuthenticatedDriver(driver: DriverSummary?) {
        val previousDriver = currentAuthDriver
        currentAuthDriver = driver
        if (driver == null) {
            if (previousDriver != null) {
                alertNotifier?.stopAlert()
                alertCoordinator.resetForNewSession()
                mutableUiState.value = DrivingSessionUiState()
            } else {
                mutableUiState.update { it.copy(authenticatedDriver = null) }
            }
            return
        }
        mutableUiState.update { state ->
            state.copy(
                authenticatedDriver = driver,
                selectedDriverId = driver.driverId
            )
        }
        if (previousDriver?.driverId != driver.driverId || mutableUiState.value.loadState is LoadState.Error) {
            refresh()
        }
    }

    fun refresh() {
        viewModelScope.launch {
            val authDriver = currentAuthDriver ?: mutableUiState.value.authenticatedDriver
            val preselectedDriverId = authDriver?.driverId ?: mutableUiState.value.selectedDriverId
            mutableUiState.value = DrivingSessionUiState(
                loadState = LoadState.Loading,
                authenticatedDriver = authDriver,
                selectedDriverId = preselectedDriverId
            )
            val driversResult = repository.getDrivers()
            val vehiclesResult = repository.getVehicles()
            val modelResult = repository.getActiveModelVersion()
            val error = listOf(driversResult, vehiclesResult, modelResult)
                .filterIsInstance<RepositoryResult.Error>()
                .firstOrNull()
            if (error != null) {
                mutableUiState.update { it.copy(loadState = LoadState.Error(error.message)) }
                return@launch
            }

            val drivers = (driversResult as RepositoryResult.Success).value
            val vehicles = (vehiclesResult as RepositoryResult.Success).value
            val model = (modelResult as RepositoryResult.Success).value
            val hasDriver = authDriver != null || drivers.isNotEmpty()
            val loadState = if (!hasDriver) {
                LoadState.Empty("Chưa có hồ sơ tài xế để bắt đầu chuyến đi.")
            } else {
                LoadState.Success
            }
            val currentSelectedVehicleId = mutableUiState.value.selectedVehicleId
            val preselectedVehicleId = when {
                vehicles.size == 1 -> vehicles.first().id
                currentSelectedVehicleId != null && vehicles.any { it.id == currentSelectedVehicleId } -> currentSelectedVehicleId
                else -> null
            }
            mutableUiState.value = DrivingSessionUiState(
                loadState = loadState,
                drivers = drivers,
                vehicles = vehicles,
                activeModel = model,
                authenticatedDriver = authDriver,
                selectedDriverId = preselectedDriverId,
                selectedVehicleId = preselectedVehicleId
            )
            if (loadState == LoadState.Success) {
                flushOfflineEvents()
            }
        }
    }

    fun addVehicle(
        plateNumber: String,
        vehicleName: String,
        vehicleType: String,
        deviceCode: String?,
        onResult: (Boolean, String?) -> Unit
    ) {
        viewModelScope.launch {
            when (val result = repository.createVehicle(plateNumber, vehicleName, vehicleType, deviceCode)) {
                is RepositoryResult.Success -> {
                    val newVehicle = result.value
                    mutableUiState.update { current ->
                        val updatedList = current.vehicles.filter { it.id != newVehicle.id } + newVehicle
                        current.copy(
                            vehicles = updatedList,
                            selectedVehicleId = newVehicle.id
                        )
                    }
                    onResult(true, null)
                }
                is RepositoryResult.Error -> {
                    onResult(false, result.message)
                }
            }
        }
    }

    fun updateVehicle(
        vehicleId: Int,
        plateNumber: String?,
        vehicleName: String?,
        vehicleType: String?,
        deviceCode: String?,
        onResult: (Boolean, String?) -> Unit
    ) {
        viewModelScope.launch {
            when (val result = repository.updateVehicle(vehicleId, plateNumber, vehicleName, vehicleType, deviceCode)) {
                is RepositoryResult.Success -> {
                    val updatedVehicle = result.value
                    mutableUiState.update { current ->
                        val updatedList = current.vehicles.map {
                            if (it.id == vehicleId) updatedVehicle else it
                        }
                        current.copy(vehicles = updatedList)
                    }
                    onResult(true, null)
                }
                is RepositoryResult.Error -> {
                    onResult(false, result.message)
                }
            }
        }
    }

    fun selectDriver(driverId: Int) {
        mutableUiState.update { state ->
            if (state.drivers.any { it.id == driverId }) state.copy(selectedDriverId = driverId) else state
        }
    }

    fun selectVehicle(vehicleId: Int) {
        mutableUiState.update { state ->
            if (state.vehicles.any { it.id == vehicleId }) state.copy(selectedVehicleId = vehicleId) else state
        }
    }

    fun createSession() {
        val state = mutableUiState.value
        if (!state.canContinue || state.sessionSubmissionState == SessionSubmissionState.Submitting) return
        val driverId = requireNotNull(state.selectedDriverId)
        val vehicleId = requireNotNull(state.selectedVehicleId)
        val modelId = requireNotNull(state.activeModel).id
        mutableUiState.update { it.copy(sessionSubmissionState = SessionSubmissionState.Submitting) }
        viewModelScope.launch {
            when (val result = repository.createSession(driverId, vehicleId, modelId)) {
                is RepositoryResult.Success -> mutableUiState.update {
                    it.copy(
                        activeSession = result.value,
                        lastEvent = null,
                        completedSession = null,
                        completedSessionEvents = emptyList(),
                        eventSubmissionState = EventSubmissionState.Idle,
                        completionState = CompletionState.Idle,
                        acknowledgementState = AcknowledgementState.Idle,
                        sessionSubmissionState = SessionSubmissionState.Success
                    )
                }
                is RepositoryResult.Error -> mutableUiState.update {
                    it.copy(sessionSubmissionState = SessionSubmissionState.Error(result.message))
                }
            }
        }
    }

    fun onMonitoringEvaluation(status: PipelineStatus, confidence: Double?, durationMs: Int?): PendingDrowsinessEvent? {
        val session = mutableUiState.value.activeSession ?: return null
        if (session.status != "ACTIVE") return null
        val triggered = alertCoordinator.onPipelineEvaluation(
            status = status,
            sessionId = session.id,
            confidence = confidence,
            durationMs = durationMs,
            ownerDriverId = session.driverId,
        ) ?: return null
        mutableUiState.update {
            it.copy(
                lastEvent = null,
                acknowledgementState = AcknowledgementState.Idle,
            )
        }
        startPersistentAlertHardware()
        dispatchAlertEventToBackend(triggered)
        return triggered
    }

    fun injectDebugDrowsyAlert(): PendingDrowsinessEvent? {
        if (!BuildConfig.DEBUG) return null
        val session = mutableUiState.value.activeSession ?: return null
        val triggered = alertCoordinator.injectTestDrowsyEvent(
            sessionId = session.id,
            ownerDriverId = session.driverId,
        ) ?: return null
        mutableUiState.update {
            it.copy(
                lastEvent = null,
                acknowledgementState = AcknowledgementState.Idle,
            )
        }
        startPersistentAlertHardware()
        dispatchAlertEventToBackend(triggered)
        return triggered
    }

    private fun startPersistentAlertHardware() {
        val settings = alertPreferencesStore?.load() ?: AlertSettings()
        alertNotifier?.triggerAlert(
            soundEnabled = settings.soundEnabled,
            volumeFraction = settings.volume,
            vibrationEnabled = settings.vibrationEnabled,
        )
    }

    fun stopPersistentAlertHardware() {
        alertNotifier?.stopAlert()
    }

    private fun dispatchAlertEventToBackend(event: PendingDrowsinessEvent) {
        if (!alertCoordinator.tryBeginSync(event.localId)) return
        viewModelScope.launch {
            try {
                when (val result = repository.createEvent(
                    sessionId = event.sessionId,
                    driverState = DriverState.Danger.wireValue,
                    alertLevel = DriverState.Danger.alertLevel,
                    confidence = event.confidence,
                    durationMs = event.durationMs,
                    clientEventId = event.localId,
                )) {
                    is RepositoryResult.Success -> {
                        val needsDeferredAck = alertCoordinator.markEventSynced(event.localId, result.value.id)
                        mutableUiState.update { state ->
                            if (state.activeSession?.id != event.sessionId) state else {
                                val active = requireNotNull(state.activeSession)
                                state.copy(
                                    activeSession = active.copy(totalAlerts = active.totalAlerts + 1),
                                    lastEvent = result.value,
                                    eventSubmissionState = EventSubmissionState.Success(result.value),
                                )
                            }
                        }
                        if (needsDeferredAck) {
                            repository.acknowledgeEvent(result.value.id)
                        }
                    }
                    is RepositoryResult.Error -> {
                        if (result.statusCode == 404 || result.statusCode == 403 || result.statusCode == 409) {
                            // Session already completed or unauthorized: stop retrying to avoid infinite loop
                            alertCoordinator.markEventPermanentlyFailed(event, result.message)
                        } else {
                            // Local alarm remains active; queue event offline with persistence for bounded retry
                            alertCoordinator.enqueueOfflineEvent(event, result.message)
                        }
                    }
                }
            } finally {
                alertCoordinator.finishSync(event.localId)
            }
        }
    }

    fun flushOfflineEvents() {
        val activeDriverId = currentAuthDriver?.driverId ?: mutableUiState.value.selectedDriverId
        val retryable = alertCoordinator.getRetryableOfflineEvents(currentDriverId = activeDriverId)
        if (retryable.isEmpty()) return
        retryable.forEach { dispatchAlertEventToBackend(it) }
    }

    fun muteActiveAlert() {
        alertCoordinator.muteCurrentAlert()
    }

    fun acknowledgeActiveAlert() {
        // Immediately stop persistent voice/siren/vibration loop on acknowledgement
        alertNotifier?.stopAlert()
        alertCoordinator.acknowledgeCurrentAlert()
        if (mutableUiState.value.lastEvent != null) {
            acknowledgeLastEvent()
        } else {
            // Offline/local-only alert acknowledged without blocking on backend
            mutableUiState.update { it.copy(acknowledgementState = AcknowledgementState.Success) }
        }
    }

    fun submitDangerEvent(confidence: Double?, durationMs: Int?) {
        submitEvent(DriverState.Danger, confidence, durationMs)
    }

    fun finishSession() {
        alertNotifier?.stopAlert()
        alertCoordinator.resetForNewSession()
        val currentState = mutableUiState.value
        val session = currentState.activeSession
        if (session == null) {
            mutableUiState.update { it.copy(completionState = CompletionState.Error("Chưa có phiên lái đang hoạt động.")) }
            return
        }
        if (currentState.completionState == CompletionState.Submitting) return
        val alreadyCompleted = currentState.completedSession?.takeIf { it.id == session.id }
        mutableUiState.update { it.copy(completionState = CompletionState.Submitting) }
        viewModelScope.launch {
            if (alreadyCompleted != null) {
                loadCompletedSessionEvents(alreadyCompleted)
                return@launch
            }
            when (val completion = repository.completeSession(session.id)) {
                is RepositoryResult.Error -> updateCompletionIfCurrent(session.id) {
                    it.copy(completionState = CompletionState.Error(completion.message))
                }
                is RepositoryResult.Success -> {
                    if (mutableUiState.value.activeSession?.id != session.id) return@launch
                    mutableUiState.update {
                        it.copy(
                            activeSession = completion.value,
                            completedSession = completion.value,
                            completedSessionEvents = emptyList()
                        )
                    }
                    loadCompletedSessionEvents(completion.value)
                }
            }
        }
    }

    private suspend fun loadCompletedSessionEvents(completedSession: com.example.driverguardian.domain.model.DrivingSession) {
        when (val events = repository.getSessionEvents(completedSession.id)) {
            is RepositoryResult.Error -> updateCompletionIfCurrent(completedSession.id) {
                it.copy(completionState = CompletionState.Error(events.message))
            }
            is RepositoryResult.Success -> updateCompletionIfCurrent(completedSession.id) {
                it.copy(
                    completedSessionEvents = events.value,
                    completionState = CompletionState.Success
                )
            }
        }
    }

    fun acknowledgeLastEvent() {
        val event = mutableUiState.value.lastEvent
        if (event == null) {
            mutableUiState.update { it.copy(acknowledgementState = AcknowledgementState.Error("Không có cảnh báo cần xác nhận.")) }
            return
        }
        if (mutableUiState.value.acknowledgementState == AcknowledgementState.Submitting) return
        mutableUiState.update { it.copy(acknowledgementState = AcknowledgementState.Submitting) }
        viewModelScope.launch {
            when (val result = repository.acknowledgeEvent(event.id)) {
                is RepositoryResult.Success -> mutableUiState.update {
                    if (it.lastEvent?.id != event.id) it else it.copy(
                        lastEvent = result.value,
                        acknowledgementState = AcknowledgementState.Success
                    )
                }
                is RepositoryResult.Error -> mutableUiState.update {
                    if (it.lastEvent?.id != event.id) it else {
                        it.copy(acknowledgementState = AcknowledgementState.Error(result.message))
                    }
                }
            }
        }
    }

    private inline fun updateCompletionIfCurrent(
        sessionId: Int,
        transform: (DrivingSessionUiState) -> DrivingSessionUiState
    ) {
        mutableUiState.update { if (it.activeSession?.id == sessionId) transform(it) else it }
    }

    fun submitEvent(driverState: DriverState, confidence: Double?, durationMs: Int?) {
        val session = mutableUiState.value.activeSession
        if (session == null) {
            mutableUiState.update {
                it.copy(eventSubmissionState = EventSubmissionState.Error("Chưa có phiên lái đang hoạt động."))
            }
            return
        }
        if (mutableUiState.value.eventSubmissionState == EventSubmissionState.Submitting) return
        mutableUiState.update { it.copy(eventSubmissionState = EventSubmissionState.Submitting) }
        viewModelScope.launch {
            when (val result = repository.createEvent(
                session.id,
                driverState.wireValue,
                driverState.alertLevel,
                confidence,
                durationMs
            )) {
                is RepositoryResult.Success -> mutableUiState.update {
                    if (it.activeSession?.id != session.id) {
                        it
                    } else {
                        val active = requireNotNull(it.activeSession)
                        it.copy(
                            activeSession = active.copy(totalAlerts = active.totalAlerts + 1),
                            lastEvent = result.value,
                            eventSubmissionState = EventSubmissionState.Success(result.value)
                        )
                    }
                }
                is RepositoryResult.Error -> mutableUiState.update {
                    if (it.activeSession?.id != session.id) it else {
                        it.copy(eventSubmissionState = EventSubmissionState.Error(result.message))
                    }
                }
            }
        }
    }

    fun consumeSessionSubmission() {
        mutableUiState.update { it.copy(sessionSubmissionState = SessionSubmissionState.Idle) }
    }

    fun consumeEventSubmission() {
        mutableUiState.update { it.copy(eventSubmissionState = EventSubmissionState.Idle) }
    }

    fun consumeAcknowledgement() {
        mutableUiState.update { it.copy(acknowledgementState = AcknowledgementState.Idle) }
    }

    fun consumeCompletion() {
        mutableUiState.update { it.copy(completionState = CompletionState.Idle) }
    }

    fun setupBypassPreparation() {
        check(BuildConfig.ENABLE_DEMO_BYPASS) {
            "Demo session bypass is disabled in Release builds."
        }
        val mockVehicles = listOf(
            Vehicle(
                id = 1,
                plateNumber = "51A-99999",
                name = "VinFast VF 8 (Demo)",
                type = "SUV",
                deviceCode = "DEV001",
                status = "ACTIVE",
                createdAt = ""
            )
        )
        val mockModel = ModelVersion(
            id = 1,
            versionName = "v1.0.0-edge",
            modelType = "PHYSICAL",
            fileName = "face_landmarker.task",
            description = "Edge AI DMS",
            isActive = "Y",
            deployedAt = ""
        )
        val fallbackDriver = currentAuthDriver ?: DriverSummary(1, "DRV001", "Tài xế Demo")
        mutableUiState.update { current ->
            current.copy(
                loadState = LoadState.Success,
                authenticatedDriver = current.authenticatedDriver ?: fallbackDriver,
                vehicles = mockVehicles,
                activeModel = mockModel,
                selectedVehicleId = 1,
                selectedDriverId = currentAuthDriver?.driverId ?: current.selectedDriverId ?: 1
            )
        }
    }

    fun startBypassSession() {
        check(BuildConfig.ENABLE_DEMO_BYPASS) {
            "Demo session bypass is disabled in Release builds."
        }
        setupBypassPreparation()
        alertCoordinator.resetForNewSession()
        val state = mutableUiState.value
        val driverId = state.selectedDriverId ?: 1
        val vehicleId = state.selectedVehicleId ?: 1
        val modelId = state.activeModel?.id ?: 1
        val mockSession = DrivingSession(
            id = 1001,
            driverId = driverId,
            vehicleId = vehicleId,
            modelVersionId = modelId,
            startTime = "2026-10-25T00:00:00Z",
            durationSeconds = 0,
            totalAlerts = 0,
            status = "ACTIVE",
            syncStatus = "OFFLINE"
        )
        mutableUiState.update {
            it.copy(
                activeSession = mockSession,
                sessionSubmissionState = SessionSubmissionState.Success
            )
        }
    }
    override fun onCleared() {
        super.onCleared()
        alertNotifier?.close()
    }
}

class DrivingSessionViewModelFactory(
    private val repository: DriverGuardianRepository,
    private val offlineQueueStorage: OfflineAlertQueueStorage? = null,
    private val alertNotifier: AlertNotifier? = null,
    private val alertPreferencesStore: AlertPreferencesStore? = null,
) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        require(modelClass.isAssignableFrom(DrivingSessionViewModel::class.java))
        return DrivingSessionViewModel(repository, offlineQueueStorage, alertNotifier, alertPreferencesStore) as T
    }
}
