# Pull Request: System Integration, Persistent Voice/Vibration Alert, Event Idempotency & ARM64 Field Acceptance

- **Source Branch:** `feature/system-integration-acceptance`
- **Target Branch:** `main` (verified against latest `origin/main` = `b15546a`, zero conflicts with `system/`)
- **Scope:** Software Engineering, Android/Backend/Oracle System Integration, AI Black-Box Interface, Persistent Alert Lifecycle, One-Click Ops Scripts & Handover Documentation.
- **Explicitly Out of Scope (Untouched):** No AI model retraining, no Fusion weight/threshold changes, no `demoGCN` merge, no `.onnx`/`.task`/`.env`/keystore committed.

---

## Summary of Changes

### 1. AI Black-Box Interface & Production Stability (Phase 5A/5B + System Integration)
- Resolved native `SIGSEGV` in `libonnxruntime.so` (`enableXnnpack = false`, `CPUExecutionProvider`, lazy session init, `sessionTokenCounter`, `failedLoadGeneration`).
- Added MediaPipe `Delegate.GPU -> Delegate.CPU` runtime fallback (verified `Delegate.GPU (Adreno 610)` on Galaxy A05s).
- Introduced `DrowsinessAiContract.kt` (`OnnxDrowsinessInferenceEngine`, `AiModelHealthStatus` including `TIMEOUT`) wired directly into `DriverMonitoringEngine`, `PreTripCheckScreen`, and `SystemInfoScreen`, plus `assets/models/model_manifest.json`.
- Moved `drowsy_classifier_fp32.onnx` asset lookup to `src/main/assets/` and filtered native ABIs to `arm64-v8a` & `x86_64` (~42% smaller APK).

### 2. P0 Persistent Voice & Vibration Alert Until Acknowledged
- Added offline Vietnamese voice (`res/raw/drowsy_warning_vi.mp3`) and urgent siren (`res/raw/drowsy_siren.wav`).
- Rewrote `AndroidAlertNotifier.kt`: immediate siren + full Vietnamese voice repeating every ~10s without cutting off speech or overlapping streams, 3-tier fallback (`res/raw` → Android TTS → `ToneGenerator`), `AudioFocus` (`USAGE_ALARM/CONTENT_TYPE_SPEECH`), continuous waveform vibration (`800ms ON / 400ms OFF`, `repeat = 0`).
- Moved `AlertNotifier` ownership into `DrivingSessionViewModel` so alerts survive screen rotation & recomposition and always release cleanly on Acknowledge, Stop Session, or `onCleared()`.
- Updated `DangerAlertScreen.kt` with live audio/vibration/sync status, prominent **`XÁC NHẬN CẢNH BÁO`** button, and safety guidance.

### 3. Event Idempotency (`client_event_id`) & Persistent Multi-Account Offline Queue
- Added backward-compatible `client_event_id` across Android (`ApiDtos.kt`, `DriverGuardianRepository.kt`, `DrivingSessionViewModel.kt`) and FastAPI (`events.py`, `drowsiness_event.py`, `test_event_idempotency.py`).
- Added non-destructive Oracle migration `system/database/schema/002_add_client_event_id.sql` (function-based unique index preserving legacy `NULL` rows).
- Added `OfflineAlertQueueStore.kt` (`SharedPreferences` persistence across app kill/restart), `acknowledge-before-sync` chaining, in-flight deduplication, auto-flush on `DrivingSessionViewModel.refresh()`, dead-letter handling (`maxSyncRetries = 3`), and multi-account isolation (`ownerDriverId`).

### 4. Authentication, Release Hardening & UI Cleanup
- Wired real Google Credential Manager sign-in (`AppNavigation.kt`); hard-gated Demo Bypass (`ENABLE_DEMO_BYPASS = false` in Release) and hid Debug DROWSY injector in Release.
- Removed production `MockData` from `PreTripCheckScreen`, `SystemInfoScreen`, `SettingsScreen` (`AlertPreferencesStore`), and `DangerAlertScreen`.

### 5. One-Click Ops Scripts & Handover Documentation
- Added `scripts/start-system.ps1`, `stop-system.ps1`, `check-system.ps1`, `install-android.ps1` (auto-discovers `adb.exe`, starts Oracle/FastAPI safely without duplicates, binds `adb reverse tcp:8001 tcp:8000`).
- Added complete documentation in `README.md` and `docs/`.

---

## Verification Evidence

- **Android Unit Tests:** `210/210 PASS` (`44` suites)
- **Backend FastAPI Tests:** `43/43 PASS` (`10` subtests)
- **ARM64 Hardware Field Acceptance (Samsung Galaxy A05s, Snapdragon 680, Android 15):**
  - `OnnxRuntimeInstrumentedTest`: `3/3 PASS` (`92.065s`)
  - Real Google Login + Session Restoration: **PASS**
  - Full Driving Session E2E (`#275`) + Oracle + History + Analytics: **PASS**
  - Offline Recovery 10-step (`#276`) after app kill: **PASS**
  - 65s Continuous Persistent Alert + Rotation + Single-Event Oracle (`#298`, `6` cycles, `1` event, `1` ack): **PASS** (audio/voice/vibration directly verified by user)
  - 15-min Full-Camera Runtime Soak Test on `c7ba4b1`: **PASS** (`456` runs / `922s` = **`0.495 Hz`** on Snapdragon 680, `P95 1,222.06 ms`, `0` timeouts, `Total PSS 361.4 → 394.5 MB`, `0` crashes/SIGSEGV/ANR)

---

## Rollback Plan

Revert the merge commit cleanly via `git revert -m 1 <merge_commit_sha>` (Oracle `CLIENT_EVENT_ID` column is nullable and 100% backward-compatible with older backend versions).
