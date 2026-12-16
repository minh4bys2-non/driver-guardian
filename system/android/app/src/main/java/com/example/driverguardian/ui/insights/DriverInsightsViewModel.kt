package com.example.driverguardian.ui.insights

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.driverguardian.data.repository.DriverGuardianRepository
import com.example.driverguardian.data.repository.RepositoryResult
import com.example.driverguardian.domain.model.DrowsinessEvent
import com.example.driverguardian.domain.model.TripSession
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

sealed interface InsightsLoadState {
    data object Idle : InsightsLoadState
    data object Loading : InsightsLoadState
    data object Success : InsightsLoadState
    data class Empty(val message: String) : InsightsLoadState
    data class Error(val message: String) : InsightsLoadState
}

data class DriverInsightsUiState(
    val loadState: InsightsLoadState = InsightsLoadState.Idle,
    val sessions: List<TripSession> = emptyList(),
    val events: List<DrowsinessEvent> = emptyList(),
)

class DriverInsightsViewModel(
    private val repository: DriverGuardianRepository,
) : ViewModel() {
    private val mutableState = MutableStateFlow(DriverInsightsUiState())
    val uiState: StateFlow<DriverInsightsUiState> = mutableState.asStateFlow()
    private var loadedDriverId: Int? = null

    fun invalidate(clearData: Boolean = false) {
        loadedDriverId = null
        if (clearData) {
            mutableState.value = DriverInsightsUiState()
        }
    }

    fun load(driverId: Int?, force: Boolean = false) {
        if (driverId == null) {
            loadedDriverId = null
            mutableState.value = DriverInsightsUiState(
                loadState = InsightsLoadState.Empty("Không xác định được tài xế để tải dữ liệu."),
            )
            return
        }
        if (!force && loadedDriverId == driverId && mutableState.value.loadState !is InsightsLoadState.Error) return
        loadedDriverId = driverId
        mutableState.value = DriverInsightsUiState(loadState = InsightsLoadState.Loading)
        viewModelScope.launch {
            when (val sessionsResult = repository.getSessions(driverId = driverId, status = null, limit = 100)) {
                is RepositoryResult.Error -> mutableState.value = DriverInsightsUiState(
                    loadState = InsightsLoadState.Error(sessionsResult.message)
                )
                is RepositoryResult.Success -> loadEvents(sessionsResult.value)
            }
        }
    }

    private suspend fun loadEvents(sessions: List<TripSession>) {
        val events = mutableListOf<DrowsinessEvent>()
        for (session in sessions) {
            when (val result = repository.getSessionEvents(session.id)) {
                is RepositoryResult.Error -> {
                    mutableState.value = DriverInsightsUiState(
                        loadState = InsightsLoadState.Error(result.message),
                        sessions = sessions,
                    )
                    return
                }
                is RepositoryResult.Success -> events += result.value
            }
        }
        mutableState.value = DriverInsightsUiState(
            loadState = if (sessions.isEmpty()) {
                InsightsLoadState.Empty("Chưa có chuyến đi hoặc sự kiện đã lưu.")
            } else InsightsLoadState.Success,
            sessions = sessions,
            events = events.sortedByDescending { it.eventTime },
        )
    }
}

class DriverInsightsViewModelFactory(
    private val repository: DriverGuardianRepository,
) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        require(modelClass.isAssignableFrom(DriverInsightsViewModel::class.java))
        return DriverInsightsViewModel(repository) as T
    }
}

