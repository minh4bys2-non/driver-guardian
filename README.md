# Driver Guardian

Hệ thống giám sát và cảnh báo buồn ngủ tài xế theo thời gian thực (**Android Kotlin/Compose + On-Device MediaPipe & ONNX FP32 + FastAPI + Oracle Database**).

---

## 1. Tính năng cốt lõi đã nghiệm thu thực tế trên ARM64

- **Giám sát đa luồng on-device:** CameraX + MediaPipe Face Landmarker (`Delegate.GPU` trên Adreno 610, tự động fallback `Delegate.CPU`) + ONNX Runtime FP32 (`drowsy_classifier_fp32.onnx`, `CPUExecutionProvider`, `enableXnnpack = false`, incremental `p4_old` cache 50 frames).
- **Cảnh báo duy trì đến khi xác nhận (Persistent Alert):** Phát còi khẩn cấp + giọng nói tiếng Việt offline (`res/raw/drowsy_warning_vi.mp3`, lặp mỗi ~10 giây không cắt ngang câu nói, fallback TTS/còi) + rung lặp liên tục (`800ms` rung / `400ms` nghỉ), sống sót qua xoay màn hình và chỉ dừng khi bấm **`XÁC NHẬN CẢNH BÁO`** hoặc kết thúc phiên.
- **Độc lập mạng & Offline Recovery:** Cảnh báo cục bộ không phụ thuộc Backend/Oracle; hàng đợi offline bền vững (`SharedPreferences`) tự động đồng bộ lại khi có mạng kèm **Idempotency (`client_event_id`)**, chuỗi `acknowledge-before-sync`, và cách ly đa tài khoản (`ownerDriverId`).
- **Xác thực bảo mật:** Android Credential Manager (Google Sign-In thật) → JWT Access/Refresh Token rotation trên FastAPI + Oracle; bản Release khóa cứng `ENABLE_DEMO_BYPASS = false` và ẩn hoàn toàn nút test debug.

---

## 2. Khởi động hệ thống nhanh (One-Click Scripts)

Tất cả script nằm tại thư mục `scripts/` (Windows PowerShell):

```powershell
# 1. Khởi động toàn hệ thống (Podman/Oracle FREEPDB1 + FastAPI + ADB Reverse 8001->8000)
.\scripts\start-system.ps1

# 2. Kiểm tra trạng thái sức khỏe từng phân hệ
.\scripts\check-system.ps1

# 3. Build & cài đặt Debug APK lên điện thoại Android kết nối USB
.\scripts\install-android.ps1 -Build -Launch

# 4. Dừng an toàn các tiến trình do script khởi động (thêm -IncludeOracle nếu muốn dừng Oracle)
.\scripts\stop-system.ps1
```

---

## 3. Tài liệu bàn giao đầy đủ

- [Kiến trúc hệ thống](docs/SYSTEM_ARCHITECTURE.md)
- [Hợp đồng giao diện AI (Black-Box Contract)](docs/AI_INTERFACE_CONTRACT.md)
- [Hướng dẫn triển khai từ đầu](docs/DEPLOYMENT_GUIDE.md)
- [Hướng dẫn kiểm thử](docs/TESTING_GUIDE.md)
- [Hướng dẫn chạy Demo / Bảo vệ đồ án](docs/DEMO_GUIDE.md)
- [Giới hạn đã biết & Phân tách phạm vi AI](docs/KNOWN_LIMITATIONS.md)
- [Báo cáo bàn giao cuối cùng](docs/FINAL_HANDOVER_REPORT.md)
- [Mô tả Pull Request hợp nhất về main](docs/PR_DESCRIPTION.md)
