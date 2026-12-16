package com.example.driverguardian.ai.alert

import com.example.driverguardian.ai.fusion.PipelineStatus
import com.example.driverguardian.data.settings.OfflineAlertQueueStorage
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

data class PendingDrowsinessEvent(
    val localId: String,
    val sessionId: Int,
    val confidence: Double?,
    val durationMs: Int?,
    val detectedAtEpochMs: Long,
    val isTestEvent: Boolean = false,
    val retryCount: Int = 0,
    val syncedRemoteEventId: Int? = null,
    val lastSyncError: String? = null,
    val pendingAcknowledge: Boolean = false,
    val isPermanentlyFailed: Boolean = false,
    val ownerDriverId: Int? = null,
)

data class ActiveAlertUiState(
    val isAlertActive: Boolean = false,
    val isMuted: Boolean = false,
    val isAcknowledged: Boolean = false,
    val isTestEvent: Boolean = false,
    val activeEvent: PendingDrowsinessEvent? = null,
    val pendingOfflineQueue: List<PendingDrowsinessEvent> = emptyList(),
    val totalTriggeredCount: Int = 0,
) {
    val deadLetterCount: Int
        get() = pendingOfflineQueue.count { it.isPermanentlyFailed }
}

data class AlertPolicyConfig(
    val debounceConsecutiveTicks: Int = 2,
    val cooldownMs: Long = 15_000L,
    val maxSyncRetries: Int = 3,
)

/**
 * Pure, deterministic alert coordinator handling debounce, cooldown, duplicate suppression,
 * prolonged DROWSY re-alerting, acknowledge/mute, persistent offline queueing, ack-before-sync,
 * in-flight sync deduplication, and bounded retry with dead-letter handling.
 * Local alerting is completely decoupled from Backend/Oracle availability.
 */
class DrowsinessAlertCoordinator(
    private val config: AlertPolicyConfig = AlertPolicyConfig(),
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val storage: OfflineAlertQueueStorage? = null,
) {
    private val _state = MutableStateFlow(
        ActiveAlertUiState(
            pendingOfflineQueue = storage?.load().orEmpty(),
        ),
    )
    val state: StateFlow<ActiveAlertUiState> = _state.asStateFlow()

    private var consecutiveDrowsyTicks: Int = 0
    private var lastTriggerTimeMs: Long = Long.MIN_VALUE
    private var localSeq: Long = 0L
    private val inFlightSyncIds = mutableSetOf<String>()

    /**
     * Evaluates a 1 Hz pipeline status update.
     * Returns a newly triggered [PendingDrowsinessEvent] when debounce + cooldown pass,
     * or null when suppressed/not drowsy.
     */
    @Synchronized
    fun onPipelineEvaluation(
        status: PipelineStatus,
        sessionId: Int,
        confidence: Double?,
        durationMs: Int?,
        ownerDriverId: Int? = null,
    ): PendingDrowsinessEvent? {
        if (status != PipelineStatus.DROWSY) {
            consecutiveDrowsyTicks = 0
            return null
        }
        consecutiveDrowsyTicks++
        if (consecutiveDrowsyTicks < config.debounceConsecutiveTicks) {
            return null
        }
        return tryTriggerAlert(
            sessionId = sessionId,
            confidence = confidence,
            durationMs = durationMs,
            ownerDriverId = ownerDriverId,
            isTestEvent = false,
            bypassDebounceAndCooldown = false,
        )
    }

    /**
     * Debug/Test-only deterministic trigger for E2E verification without depending on AI prediction quality.
     */
    @Synchronized
    fun injectTestDrowsyEvent(
        sessionId: Int,
        confidence: Double? = 0.95,
        durationMs: Int? = 2500,
        ownerDriverId: Int? = null,
    ): PendingDrowsinessEvent? = tryTriggerAlert(
        sessionId = sessionId,
        confidence = confidence,
        durationMs = durationMs,
        ownerDriverId = ownerDriverId,
        isTestEvent = true,
        bypassDebounceAndCooldown = true,
    )

    private fun tryTriggerAlert(
        sessionId: Int,
        confidence: Double?,
        durationMs: Int?,
        ownerDriverId: Int?,
        isTestEvent: Boolean,
        bypassDebounceAndCooldown: Boolean,
    ): PendingDrowsinessEvent? {
        val now = clockMs()
        val current = _state.value
        if (!bypassDebounceAndCooldown) {
            if (current.isAlertActive && !current.isAcknowledged) return null
            if (lastTriggerTimeMs != Long.MIN_VALUE && (now - lastTriggerTimeMs) < config.cooldownMs) return null
        }
        lastTriggerTimeMs = now
        val event = PendingDrowsinessEvent(
            localId = "evt-${sessionId}-${++localSeq}-$now",
            sessionId = sessionId,
            confidence = confidence,
            durationMs = durationMs,
            detectedAtEpochMs = now,
            isTestEvent = isTestEvent,
            ownerDriverId = ownerDriverId,
        )
        _state.value = current.copy(
            isAlertActive = true,
            isMuted = false,
            isAcknowledged = false,
            isTestEvent = isTestEvent,
            activeEvent = event,
            totalTriggeredCount = current.totalTriggeredCount + 1,
        )
        return event
    }

    @Synchronized
    fun muteCurrentAlert() {
        _state.value = _state.value.copy(isMuted = true)
    }

    /**
     * Acknowledges the active alert locally. If the active event has not synced to Backend yet,
     * marks `pendingAcknowledge = true` so the acknowledgement is automatically chained once synced.
     */
    @Synchronized
    fun acknowledgeCurrentAlert() {
        consecutiveDrowsyTicks = 0
        lastTriggerTimeMs = clockMs()
        val cur = _state.value
        val active = cur.activeEvent
        val needsDeferredAck = active != null && active.syncedRemoteEventId == null
        val updatedActive = if (needsDeferredAck) active!!.copy(pendingAcknowledge = true) else active
        val updatedQueue = if (needsDeferredAck && active != null) {
            cur.pendingOfflineQueue.map {
                if (it.localId == active.localId) it.copy(pendingAcknowledge = true) else it
            }
        } else {
            cur.pendingOfflineQueue
        }
        _state.value = cur.copy(
            isAlertActive = false,
            isMuted = true,
            isAcknowledged = true,
            activeEvent = updatedActive,
            pendingOfflineQueue = updatedQueue,
        )
        if (needsDeferredAck) {
            storage?.save(updatedQueue)
        }
    }

    /**
     * Deduplication guard ensuring a single event is never double-POSTed concurrently.
     */
    @Synchronized
    fun tryBeginSync(localId: String): Boolean = inFlightSyncIds.add(localId)

    @Synchronized
    fun finishSync(localId: String) {
        inFlightSyncIds.remove(localId)
    }

    /**
     * Marks an event as synced with Backend and returns `true` if a deferred
     * `POST /events/{remoteEventId}/acknowledge` must now be sent.
     */
    @Synchronized
    fun markEventSynced(localId: String, remoteEventId: Int): Boolean {
        val cur = _state.value
        val queuedEntry = cur.pendingOfflineQueue.firstOrNull { it.localId == localId }
        val activeMatches = cur.activeEvent?.localId == localId
        val shouldChainAck = (queuedEntry?.pendingAcknowledge == true) ||
            (activeMatches && cur.activeEvent?.pendingAcknowledge == true)

        val updatedActive = cur.activeEvent?.let {
            if (it.localId == localId) {
                it.copy(
                    syncedRemoteEventId = remoteEventId,
                    lastSyncError = null,
                    isPermanentlyFailed = false,
                )
            } else {
                it
            }
        }
        val updatedQueue = cur.pendingOfflineQueue.filterNot { it.localId == localId }
        _state.value = cur.copy(
            activeEvent = updatedActive,
            pendingOfflineQueue = updatedQueue,
        )
        storage?.save(updatedQueue)
        return shouldChainAck
    }

    @Synchronized
    fun enqueueOfflineEvent(event: PendingDrowsinessEvent, errorMessage: String) {
        val cur = _state.value
        val existing = cur.pendingOfflineQueue.firstOrNull { it.localId == event.localId }
        val activePendingAck = cur.activeEvent?.takeIf { it.localId == event.localId }?.pendingAcknowledge == true
        val nextRetry = (existing?.retryCount ?: event.retryCount) + 1
        val permanentlyFailed = nextRetry >= config.maxSyncRetries
        val updatedEvent = event.copy(
            retryCount = nextRetry,
            lastSyncError = errorMessage,
            pendingAcknowledge = event.pendingAcknowledge || (existing?.pendingAcknowledge == true) || activePendingAck,
            isPermanentlyFailed = permanentlyFailed,
        )
        val newQueue = cur.pendingOfflineQueue.filterNot { it.localId == event.localId } + updatedEvent
        val updatedActive = cur.activeEvent?.let {
            if (it.localId == event.localId) updatedEvent else it
        }
        _state.value = cur.copy(
            activeEvent = updatedActive,
            pendingOfflineQueue = newQueue,
        )
        storage?.save(newQueue)
    }

    @Synchronized
    fun markEventPermanentlyFailed(event: PendingDrowsinessEvent, errorMessage: String) {
        val cur = _state.value
        val updatedEvent = event.copy(
            lastSyncError = errorMessage,
            isPermanentlyFailed = true,
        )
        val newQueue = cur.pendingOfflineQueue.filterNot { it.localId == event.localId } + updatedEvent
        val updatedActive = cur.activeEvent?.let {
            if (it.localId == event.localId) updatedEvent else it
        }
        _state.value = cur.copy(
            activeEvent = updatedActive,
            pendingOfflineQueue = newQueue,
        )
        storage?.save(newQueue)
    }

    @Synchronized
    fun getRetryableOfflineEvents(currentDriverId: Int? = null): List<PendingDrowsinessEvent> =
        _state.value.pendingOfflineQueue.filter {
            it.syncedRemoteEventId == null &&
                !it.isPermanentlyFailed &&
                it.retryCount < config.maxSyncRetries &&
                it.localId !in inFlightSyncIds &&
                (currentDriverId == null || it.ownerDriverId == null || it.ownerDriverId == currentDriverId)
        }

    @Synchronized
    fun clearDeadLetterEvents(): Int {
        val cur = _state.value
        val removed = cur.pendingOfflineQueue.count { it.isPermanentlyFailed }
        if (removed == 0) return 0
        val remaining = cur.pendingOfflineQueue.filterNot { it.isPermanentlyFailed }
        _state.value = cur.copy(pendingOfflineQueue = remaining)
        storage?.save(remaining)
        return removed
    }

    @Synchronized
    fun resetForNewSession() {
        consecutiveDrowsyTicks = 0
        lastTriggerTimeMs = Long.MIN_VALUE
        _state.value = _state.value.copy(
            isAlertActive = false,
            isMuted = false,
            isAcknowledged = false,
            isTestEvent = false,
            activeEvent = null,
        )
    }
}
