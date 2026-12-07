# TESTING GUIDE — DRIVER GUARDIAN

## 1. Kiểm thử tự động (Automated Suites)

### Android Unit Tests (`210/210 PASS`)
```powershell
cd system\android
.\gradlew.bat testDebugUnitTest --no-daemon
```
Bao gồm: Physical Branch, Fusion Engine, ONNX FP32 Contract (`OnnxNeuralClassifierTest`), Golden Parity & Lifecycle (`Phase5BGoldenParityAndLifecycleTest`), Alert Coordinator + Persistent Offline Queue + Multi-Account Isolation + Persistent Alert (`SystemIntegrationAlertAndAiTest`), Auth & Session ViewModels.

### Backend FastAPI Tests (`43/43 PASS`)
```powershell
cd system\backend
$env:GOOGLE_CLIENT_ID="test-google-client-id"
$env:JWT_SECRET_KEY="test-jwt-secret-key-for-unit-tests-only"
$env:DB_USER="test_user"; $env:DB_PASSWORD="test_password"; $env:DB_HOST="127.0.0.1"; $env:DB_PORT="1521"; $env:DB_SERVICE="FREEPDB1"
.\.venv\Scripts\python -m pytest -v tests/
```
Bao gồm: Auth (`12`), Error Handling (`2`), Event Idempotency (`4`), Onboarding & Vehicles (`12`), Smoke (`4`), Trip Lifecycle (`9`).

### Android Instrumentation trên thiết bị ARM64 thật (`3/3 PASS`)
```powershell
adb -s <SERIAL> shell am instrument -w -r -e class com.example.driverguardian.ai.neural.OnnxRuntimeInstrumentedTest com.example.driverguardian.test/androidx.test.runner.AndroidJUnitRunner
```

---

## 2. Kiểm thử tích hợp thực địa (Field E2E)

1. Khởi chạy `.\scripts\start-system.ps1` và kiểm tra `.\scripts\check-system.ps1` báo xanh toàn bộ.
2. **Google Auth:** Đăng nhập thủ công bằng Google → force-stop app → mở lại xác nhận Session Restoration.
3. **Full Driving Session:** `PreTripCheck` → `Create Session` → `ActiveDriving` (CameraX + MediaPipe GPU + ONNX FP32) → bấm `Test` → kiểm tra còi + giọng nói tiếng Việt lặp 10s + rung lặp 800/400ms trong `>= 60s` + xoay màn hình → bấm `XÁC NHẬN CẢNH BÁO` → `Kết thúc chuyến` → kiểm tra `TripSummary`, `TripHistory`, `AlertHistory`, `Analytics` và bảng Oracle (`1` event, `1` `ALERT_ACTIONS`).
4. **Offline Recovery:** Bắt đầu phiên → chạy `adb reverse --remove-all` → bấm `Test` → xác nhận offline → `am force-stop` → khôi phục `adb reverse tcp:8001 tcp:8000` → mở lại app → kiểm tra Oracle tự động nhận đủ event + acknowledge không trùng lặp.
