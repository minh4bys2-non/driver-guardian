package com.example.driverguardian.ui.auth

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.driverguardian.BuildConfig
import com.example.driverguardian.data.auth.AuthState
import com.example.driverguardian.data.repository.AuthRepository
import com.example.driverguardian.data.repository.RepositoryResult
import com.example.driverguardian.domain.model.DriverSummary
import com.example.driverguardian.domain.model.UserProfile
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

sealed interface AuthUiState {
    data object Initial : AuthUiState
    data object Loading : AuthUiState
    data class Authenticated(val user: UserProfile) : AuthUiState
    data class UnlinkedDriver(val user: UserProfile) : AuthUiState
    data object Unauthenticated : AuthUiState
    data class Error(val message: String) : AuthUiState
}

class AuthViewModel(
    private val authRepository: AuthRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow<AuthUiState>(AuthUiState.Initial)
    val uiState: StateFlow<AuthUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            authRepository.authState.collect { state ->
                _uiState.value = when (state) {
                    is AuthState.Authenticated -> AuthUiState.Authenticated(state.user)
                    is AuthState.UnlinkedDriver -> AuthUiState.UnlinkedDriver(state.user)
                    is AuthState.Authenticating -> AuthUiState.Loading
                    is AuthState.Error -> AuthUiState.Error(state.message)
                    is AuthState.Unauthenticated -> AuthUiState.Unauthenticated
                }
            }
        }
    }

    private var restorationStarted = false

    fun restoreSession() {
        // Activity recreation retains this ViewModel; do not repeat restoration on rotation.
        if (restorationStarted) return
        restorationStarted = true
        viewModelScope.launch {
            _uiState.value = AuthUiState.Loading
            when (val result = authRepository.restoreSession()) {
                is RepositoryResult.Success -> {
                    val user = result.value
                    if (user == null) {
                        _uiState.value = AuthUiState.Unauthenticated
                    } else {
                        _uiState.value = if (user.role == "DRIVER" && user.driver == null) {
                            AuthUiState.UnlinkedDriver(user)
                        } else {
                            AuthUiState.Authenticated(user)
                        }
                    }
                }
                is RepositoryResult.Error -> {
                    _uiState.value = AuthUiState.Unauthenticated
                }
            }
        }
    }

    fun loginWithGoogle(idToken: String) {
        viewModelScope.launch {
            _uiState.value = AuthUiState.Loading
            when (val result = authRepository.loginWithGoogle(idToken)) {
                is RepositoryResult.Success -> {
                    // Handled by state flow
                }
                is RepositoryResult.Error -> {
                    _uiState.value = AuthUiState.Error(result.message)
                }
            }
        }
    }

    fun logout() {
        viewModelScope.launch {
            _uiState.value = AuthUiState.Loading
            authRepository.logout()
            _uiState.value = AuthUiState.Unauthenticated
        }
    }

    fun onGoogleSignInError(message: String) {
        _uiState.value = AuthUiState.Error(message)
    }

    fun clearError() {
        _uiState.value = AuthUiState.Unauthenticated
    }

    fun bypassLogin() {
        check(BuildConfig.ENABLE_DEMO_BYPASS) {
            "Demo login bypass is disabled in Release builds."
        }
        val mockUser = UserProfile(
            userId = 1,
            email = "demo.driver@driverguardian.com",
            displayName = "Tài xế Demo",
            avatarUrl = null,
            role = "DRIVER",
            driver = DriverSummary(
                driverId = 1,
                driverCode = "DRV001",
                fullName = "Tài xế Demo"
            )
        )
        _uiState.value = AuthUiState.Authenticated(mockUser)
    }
}

class AuthViewModelFactory(
    private val authRepository: AuthRepository
) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        return AuthViewModel(authRepository) as T
    }
}
