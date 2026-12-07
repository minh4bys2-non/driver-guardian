# SYSTEM ARCHITECTURE — DRIVER GUARDIAN

## 1. Tổng quan 3 tầng

```text
[Android Client (ARM64 / Jetpack Compose)]
  ├── CameraX -> Thread 1A (Ingest) -> Thread 1B (MediaPipe GPU/CPU + PhysicalBranch)
  ├── Thread 2 (HeavyComputeWorker) -> OnnxDrowsinessInferenceEngine (FP32 ONNX CPU EP)
  ├── DrowsinessAlertCoordinator (Debounce, Cooldown, Persistent Offline Queue, ownerDriverId)
  ├── AndroidAlertNotifier (Siren + Offline VI Voice + 800/400ms Waveform Vibration, ViewModel-scoped)
  └── Retrofit + OkHttp (JWT Bearer + Refresh Rotation + client_event_id Idempotency)
            │
            ▼  HTTP/HTTPS (USB adb reverse 8001->8000 in dev; HTTPS TLS in production)
[FastAPI Backend (Python 3.12 / Uvicorn)]
  ├── /auth/* (Google ID Token verification, JWT access/refresh rotation, logout revocation)
  ├── /drivers/*, /vehicles/*, /model-versions/active
  ├── /sessions/* (FOR UPDATE row locks, single DB timestamp completion, history join)
  └── /events/* (client_event_id idempotent insert + IntegrityError fallback + idempotent acknowledge)
            │
            ▼  python-oracledb (thin mode, TCP 1521)
[Oracle Database Free (FREEPDB1)]
  └── 8 Tables: USERS, AUTH_REFRESH_TOKENS, DRIVERS, VEHICLES, MODEL_VERSIONS,
                DRIVING_SESSIONS, DROWSINESS_EVENTS (+ CLIENT_EVENT_ID unique index), ALERT_ACTIONS
```

---

## 2. Kiến trúc đa luồng & Vòng đời cảnh báo trên Android

- **Thread 1A (`CameraIngestThread`):** Nhận khung hình RGBA_8888 từ CameraX, cân bằng sáng tùy chọn, chuyển tiếp conflated sang Thread 1B.
- **Thread 1B (`UnifiedPhysicalThread`):** Chạy `MediaPipeFaceLandmarkerClient` (`Delegate.GPU` trên Adreno 610, tự fallback `Delegate.CPU` nếu GL lỗi), tính EAR/PERCLOS, MAR/Yawn, Head Pose, đồng thời nạp buffer 5 FPS cho nhánh Neural.
- **Thread 2 (`HeavyComputeWorker`) + Thread 3 (`OnnxIntraOpPool`, `2` threads):** Chạy `WindowEvaluationEngine` + `OnnxDrowsinessInferenceEngine` (lazy init khi vào phiên, `enableXnnpack = false`), xuất `MonitoringSnapshot` & `MonitoringRuntimeState` lên UI.
- **Alert Lifecycle (`DrivingSessionViewModel`):**
  - Sở hữu `DrowsinessAlertCoordinator` và `AndroidAlertNotifier` → **không bị hủy khi xoay màn hình hay Compose recomposition**.
  - `acknowledgeActiveAlert()`, `finishSession()`, và `onCleared()` đảm bảo dừng còi/giọng nói/rung và giải phóng `MediaPlayer` + `AudioFocus` + `Vibrator` ngay lập tức.
