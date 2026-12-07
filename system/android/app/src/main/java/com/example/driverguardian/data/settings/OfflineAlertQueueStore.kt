package com.example.driverguardian.data.settings

import android.content.Context
import com.example.driverguardian.ai.alert.PendingDrowsinessEvent
import org.json.JSONArray
import org.json.JSONObject

/**
 * Persistence contract for offline drowsiness alert queue so unsynced events
 * survive process death and app restarts.
 */
interface OfflineAlertQueueStorage {
    fun load(): List<PendingDrowsinessEvent>
    fun save(events: List<PendingDrowsinessEvent>)
}

class SharedPreferencesOfflineAlertQueueStorage(
    context: Context,
) : OfflineAlertQueueStorage {

    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    override fun load(): List<PendingDrowsinessEvent> {
        val raw = prefs.getString(KEY_QUEUE_JSON, null) ?: return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            buildList(arr.length()) {
                for (i in 0 until arr.length()) {
                    val obj = arr.getJSONObject(i)
                    add(
                        PendingDrowsinessEvent(
                            localId = obj.getString("localId"),
                            sessionId = obj.getInt("sessionId"),
                            confidence = if (obj.isNull("confidence")) null else obj.getDouble("confidence"),
                            durationMs = if (obj.isNull("durationMs")) null else obj.getInt("durationMs"),
                            detectedAtEpochMs = obj.getLong("detectedAtEpochMs"),
                            isTestEvent = obj.optBoolean("isTestEvent", false),
                            retryCount = obj.optInt("retryCount", 0),
                            syncedRemoteEventId = if (obj.isNull("syncedRemoteEventId")) null else obj.getInt("syncedRemoteEventId"),
                            lastSyncError = if (obj.isNull("lastSyncError")) null else obj.optString("lastSyncError"),
                            pendingAcknowledge = obj.optBoolean("pendingAcknowledge", false),
                            isPermanentlyFailed = obj.optBoolean("isPermanentlyFailed", false),
                            ownerDriverId = if (obj.isNull("ownerDriverId")) null else obj.optInt("ownerDriverId"),
                        ),
                    )
                }
            }
        }.getOrDefault(emptyList())
    }

    override fun save(events: List<PendingDrowsinessEvent>) {
        val arr = JSONArray()
        events.forEach { e ->
            val obj = JSONObject().apply {
                put("localId", e.localId)
                put("sessionId", e.sessionId)
                put("confidence", e.confidence ?: JSONObject.NULL)
                put("durationMs", e.durationMs ?: JSONObject.NULL)
                put("detectedAtEpochMs", e.detectedAtEpochMs)
                put("isTestEvent", e.isTestEvent)
                put("retryCount", e.retryCount)
                put("syncedRemoteEventId", e.syncedRemoteEventId ?: JSONObject.NULL)
                put("lastSyncError", e.lastSyncError ?: JSONObject.NULL)
                put("pendingAcknowledge", e.pendingAcknowledge)
                put("isPermanentlyFailed", e.isPermanentlyFailed)
                put("ownerDriverId", e.ownerDriverId ?: JSONObject.NULL)
            }
            arr.put(obj)
        }
        prefs.edit().putString(KEY_QUEUE_JSON, arr.toString()).apply()
    }

    companion object {
        private const val PREFS_NAME = "driver_guardian_offline_alert_queue"
        private const val KEY_QUEUE_JSON = "pending_events_v1"
    }
}
