# DEPLOYMENT GUIDE — DRIVER GUARDIAN

## 1. Yêu cầu môi trường

- **Máy chủ / PC Windows:** Podman Desktop (hoặc Docker) với container `oracle-free-lite` (`FREEPDB1`), Python `3.12+`, JDK `17`, Android SDK (`compileSdk 36`, `platform-tools/adb.exe`).
- **Thiết bị Android:** Android `10+` (`minSdk 29`), kiến trúc `arm64-v8a` (đã nghiệm thu thực tế trên Samsung Galaxy A05s, Android 15).

---

## 2. Cấu hình bí mật & Tài nguyên ngoài Git

1. **Backend `.env`** (`system/backend/.env`, KHÔNG commit):
   ```ini
   DB_USER=<oracle_user>
   DB_PASSWORD=<oracle_password>
   DB_HOST=127.0.0.1
   DB_PORT=1521
   DB_SERVICE=FREEPDB1
   GOOGLE_CLIENT_ID=<google_oauth_web_client_id>
   JWT_SECRET_KEY=<random_secret_min_32_chars>
   ```
2. **Oracle Migration (chạy 1 lần trên DB chưa có cột `CLIENT_EVENT_ID`):**
   - Áp dụng `system/database/schema/001_driver_guardian_schema.sql` (nếu DB mới) và `system/database/schema/002_add_client_event_id.sql` (không làm mất dữ liệu cũ).
3. **Android AI Model Assets** (đặt vào `system/android/app/src/main/assets/`, KHÔNG commit):
   - `drowsy_classifier_fp32.onnx` (`4BD7293E...`)
   - `face_landmarker.task` (`64184E22...`)
4. **Android `local.properties`:**
   ```properties
   sdk.dir=C\:\\Users\\<USER>\\AppData\\Local\\Android\\Sdk
   GOOGLE_SERVER_CLIENT_ID=<google_oauth_web_client_id>
   ```

---

## 3. Khởi chạy One-Click (Dev / Demo qua USB)

> **Lưu ý cổng trên Samsung Galaxy A05s:** Điện thoại có tiến trình hệ thống chiếm cổng `8000`, nên mặc định script ánh xạ **`adb reverse tcp:8001 tcp:8000`** và build Debug APK với `-PDRIVER_GUARDIAN_API_BASE_URL=http://127.0.0.1:8001/`.

```powershell
# Khởi động Oracle + FastAPI + ADB Reverse 8001->8000
.\scripts\start-system.ps1

# Build & cài đặt Debug APK lên điện thoại thật
.\scripts\install-android.ps1 -Build -Launch

# Kiểm tra trạng thái toàn hệ thống
.\scripts\check-system.ps1

# Dừng hệ thống an toàn
.\scripts\stop-system.ps1
```

---

## 4. Triển khai Production (HTTPS & Signed Release APK)

1. Đặt FastAPI sau reverse proxy TLS (Nginx/Caddy/Cloudflare) để phục vụ qua **`https://<domain>/`**.
2. Build Release APK với URL HTTPS:
   ```powershell
   cd system\android
   .\gradlew.bat assembleRelease "-PDRIVER_GUARDIAN_API_BASE_URL=https://<your-domain>/"
   ```
3. Ký `app-release-unsigned.apk` bằng keystore production được cấp phép (không commit keystore lên Git).
