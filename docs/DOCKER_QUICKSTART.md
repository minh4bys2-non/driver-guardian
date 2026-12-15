# Chạy Nhanh Driver Guardian (Docker + Android)

## 1. Chép file gửi kèm vào repo
- `debug.keystore` → `system/android/debug.keystore`

## 2. Chạy Docker (Oracle + Backend)
Mở **Docker Desktop**, chạy tại thư mục gốc repo:
```bash
docker compose up -d --build
```
Đợi ~30–60s, kiểm tra `http://localhost:8000/health/database` trả `200 OK`.  
*(Dừng: `docker compose down` | Reset DB: `docker compose down -v`.)*

## 3. Chạy Android (thêm 1 dòng vào `system/android/local.properties` rồi bấm Run)
- **Máy ảo (Emulator):** Tạo AVD **`Google Play x86_64`** (API 34/35), đăng nhập sẵn Gmail trên Play Store, chỉnh **Camera Front = `Webcam0`**, thêm vào `local.properties`:
  ```properties
  DRIVER_GUARDIAN_API_BASE_URL=http://10.0.2.2:8000/
  ```
- **Điện thoại (USB):** Chạy `adb reverse tcp:8001 tcp:8000`, thêm vào `local.properties`:
  ```properties
  DRIVER_GUARDIAN_API_BASE_URL=http://127.0.0.1:8001/
  ```
- **Điện thoại (Wi-Fi LAN):** Thêm IP máy chạy Docker vào `local.properties`:
  ```properties
  DRIVER_GUARDIAN_API_BASE_URL=http://<IP_LAN>:8000/
  ```

*(Nếu cài đè APK cũ bị lỗi Google Sign-In, gỡ app cũ rồi cài lại.)*
