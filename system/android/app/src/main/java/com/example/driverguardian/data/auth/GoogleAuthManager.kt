package com.example.driverguardian.data.auth

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.util.Log
import androidx.credentials.Credential
import androidx.credentials.CredentialManager
import androidx.credentials.CustomCredential
import androidx.credentials.GetCredentialRequest
import androidx.credentials.GetCredentialResponse
import androidx.credentials.exceptions.GetCredentialCancellationException
import androidx.credentials.exceptions.NoCredentialException
import com.google.android.libraries.identity.googleid.GetGoogleIdOption
import com.google.android.libraries.identity.googleid.GetSignInWithGoogleOption
import com.google.android.libraries.identity.googleid.GoogleIdTokenCredential

class GoogleSignInCancelledException(
    message: String = "Người dùng đã hủy đăng nhập Google.",
    cause: Throwable? = null
) : Exception(message, cause)

class GoogleAuthManager(
    private val context: Context,
    val serverClientId: String,
    private val credentialManager: CredentialManager = CredentialManager.create(context)
) {
    /**
     * Recommended sign-in flow:
     * 1. Prefer GetGoogleIdOption (BeginSignInController) with filterByAuthorizedAccounts = false
     *    so Google Play Services surfaces real OAuth errors (e.g. 10: DEVELOPER_ERROR / 28444)
     *    instead of swallowing them as "activity is cancelled by the user." in credentials 1.3.0.
     * 2. Fall back to GetSignInWithGoogleOption only when NoCredentialException occurs.
     */
    suspend fun signIn(activityContext: Context = context): Result<String> {
        if (serverClientId.isBlank()) {
            return Result.failure(
                IllegalStateException("GOOGLE_SERVER_CLIENT_ID chưa được cấu hình trên ứng dụng.")
            )
        }

        val resolvedContext = activityContext.findActivity() ?: activityContext

        val googleIdOption = GetGoogleIdOption.Builder()
            .setFilterByAuthorizedAccounts(false)
            .setServerClientId(serverClientId)
            .setAutoSelectEnabled(false)
            .build()

        val primaryRequest = GetCredentialRequest.Builder()
            .addCredentialOption(googleIdOption)
            .build()

        try {
            val response = credentialManager.getCredential(
                request = primaryRequest,
                context = resolvedContext
            )
            return Result.success(extractIdToken(response.credential))
        } catch (e: GetCredentialCancellationException) {
            Log.w(TAG, "Google sign-in cancelled by user during GetGoogleIdOption", e)
            return Result.failure(
                GoogleSignInCancelledException("Người dùng đã hủy đăng nhập Google.", e)
            )
        } catch (e: NoCredentialException) {
            Log.w(TAG, "NoCredentialException on GetGoogleIdOption; falling back to GetSignInWithGoogleOption", e)
        } catch (e: Exception) {
            Log.e(TAG, "GetGoogleIdOption failed: ${e::class.java.simpleName}: ${e.message}", e)
            return Result.failure(IllegalStateException(formatDiagnosticMessage(e, isFallbackButton = false), e))
        }

        return getGoogleIdTokenFromButton(resolvedContext).fold(
            onSuccess = { Result.success(it) },
            onFailure = { e ->
                Log.e(TAG, "Fallback GetSignInWithGoogleOption failed: ${e::class.java.simpleName}: ${e.message}", e)
                Result.failure(IllegalStateException(formatDiagnosticMessage(e, isFallbackButton = true), e))
            }
        )
    }

    /**
     * Explicit Sign in with Google button flow.
     */
    suspend fun getGoogleIdTokenFromButton(activityContext: Context = context): Result<String> {
        if (serverClientId.isBlank()) {
            return Result.failure(
                IllegalStateException("GOOGLE_SERVER_CLIENT_ID chưa được cấu hình trên ứng dụng.")
            )
        }

        val resolvedContext = activityContext.findActivity() ?: activityContext

        val signInWithGoogleOption = GetSignInWithGoogleOption.Builder(serverClientId)
            .build()

        val request = GetCredentialRequest.Builder()
            .addCredentialOption(signInWithGoogleOption)
            .build()

        return try {
            val response: GetCredentialResponse = credentialManager.getCredential(
                request = request,
                context = resolvedContext
            )
            Result.success(extractIdToken(response.credential))
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * Bottom-sheet flow.
     * First try: GetGoogleIdOption with filterByAuthorizedAccounts = true.
     * If no authorized credential exists: retry with filterByAuthorizedAccounts = false
     * to allow users to select other Google accounts present on the device.
     */
    suspend fun getGoogleIdTokenFromBottomSheet(activityContext: Context = context): Result<String> {
        if (serverClientId.isBlank()) {
            return Result.failure(
                IllegalStateException("GOOGLE_SERVER_CLIENT_ID chưa được cấu hình trên ứng dụng.")
            )
        }

        val resolvedContext = activityContext.findActivity() ?: activityContext

        // 1. Try with authorized accounts first
        val authorizedOption = GetGoogleIdOption.Builder()
            .setFilterByAuthorizedAccounts(true)
            .setServerClientId(serverClientId)
            .setAutoSelectEnabled(false)
            .build()

        val authorizedRequest = GetCredentialRequest.Builder()
            .addCredentialOption(authorizedOption)
            .build()

        try {
            val response: GetCredentialResponse = credentialManager.getCredential(
                request = authorizedRequest,
                context = resolvedContext
            )
            return Result.success(extractIdToken(response.credential))
        } catch (e: GetCredentialCancellationException) {
            // User cancelled; do not force second prompt
            return Result.failure(e)
        } catch (e: Exception) {
            // No authorized credential or other error; retry with filterByAuthorizedAccounts = false
        }

        // 2. Retry with all accounts on device
        val allAccountsOption = GetGoogleIdOption.Builder()
            .setFilterByAuthorizedAccounts(false)
            .setServerClientId(serverClientId)
            .setAutoSelectEnabled(false)
            .build()

        val allAccountsRequest = GetCredentialRequest.Builder()
            .addCredentialOption(allAccountsOption)
            .build()

        return try {
            val response: GetCredentialResponse = credentialManager.getCredential(
                request = allAccountsRequest,
                context = resolvedContext
            )
            Result.success(extractIdToken(response.credential))
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    /**
     * Legacy default sign-in method: delegates to the explicit button flow.
     * Production UI uses signIn(activityContext) to prefer GetGoogleIdOption with fallback.
     */
    suspend fun getGoogleIdToken(): Result<String> = getGoogleIdTokenFromButton()

    private fun extractIdToken(credential: Credential): String {
        if (credential is GoogleIdTokenCredential) {
            return credential.idToken
        }
        if (credential is CustomCredential &&
            (credential.type == GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_CREDENTIAL ||
             credential.type == GoogleIdTokenCredential.TYPE_GOOGLE_ID_TOKEN_SIWG_CREDENTIAL)
        ) {
            val googleIdTokenCredential = GoogleIdTokenCredential.createFrom(credential.data)
            return googleIdTokenCredential.idToken
        }
        throw IllegalStateException("Định dạng thông tin Google Credential không hợp lệ: ${credential.type}")
    }

    private fun formatDiagnosticMessage(error: Throwable, isFallbackButton: Boolean): String {
        val raw = error.message.orEmpty()
        val isOAuthConfigError = raw.contains("DEVELOPER_ERROR", ignoreCase = true) ||
            raw.contains("Caller not whitelisted", ignoreCase = true) ||
            raw.contains("28444") ||
            Regex("""\b10:""").containsMatchIn(raw)

        if (isOAuthConfigError) {
            return "Lỗi cấu hình Google OAuth ($raw). Kiểm tra SHA-1 / system/android/debug.keystore và Test users trên Google Cloud Console."
        }

        if (isFallbackButton && error is GetCredentialCancellationException) {
            return "Đăng nhập Google bị hủy hoặc bị Google Play Services từ chối (có thể do lệch SHA-1 debug.keystore hoặc Gmail chưa nằm trong danh sách Test users)."
        }

        return raw.ifBlank { "Đăng nhập Google thất bại (${error::class.java.simpleName})." }
    }

    private fun Context.findActivity(): Activity? {
        var current: Context? = this
        while (current is ContextWrapper) {
            if (current is Activity) return current
            current = current.baseContext
        }
        return current as? Activity
    }

    private companion object {
        const val TAG = "GoogleAuthManager"
    }
}
