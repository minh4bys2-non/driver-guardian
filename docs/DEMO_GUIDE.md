# DEMO GUIDE — DRIVER GUARDIAN (BẢO VỆ ĐỒ ÁN)

## 1. Chuẩn bị trước buổi demo (2 phút)

1. Cắm điện thoại **Samsung Galaxy A05s** vào laptop bằng cáp USB ổn định (bật USB Debugging).
2. Mở PowerShell tại thư mục gốc dự án và chạy:
   ```powershell
   .\scripts\start-system.ps1
   .\scripts\check-system.ps1
   ```
   Xác nhận tất cả dòng đều báo xanh: `[Oracle] running healthy`, `[FastAPI] 200 OK`, `[Database] 200 OK`, `[Phone] 200 OK`.
3. Kiểm tra âm lượng báo thức (Alarm volume) trên điện thoại đang bật ở mức dễ nghe.

---

## 2. Kịch bản trình diễn 5 phút

1. **Đăng nhập Google thật:** Mở Driver Guardian → bấm *"Tiếp tục với Google"* → vào màn hình chính hiển thị tên tài xế, mã tài xế, biển số xe và trạng thái Camera/AI thật (không MockData).
2. **Kiểm tra trước chuyến đi (`PreTripCheckScreen`):** Cho hội đồng thấy 4 kiểm tra thực tế đều xanh: Quyền Camera, Model ONNX FP32 On-Device (`CPU EP`), Kết nối FastAPI, Mô hình Backend Active.
3. **Giám sát thời gian thực (`ActiveDrivingScreen`):** Bấm *"Bắt đầu giám sát"* → hiển thị camera trước live, MediaPipe GPU (Adreno 610), `p4_old Cache: 50/50`, điểm ONNX FP32 và `Phiên #... • ACTIVE • SYNCED`.
4. **Cảnh báo duy trì (Persistent Voice + Siren + Vibration):** Bấm nút debug `Test` (chỉ có trên bản Debug) → điện thoại phát ngay tiếng còi + giọng nói tiếng Việt *"Cảnh báo! Bạn đang có dấu hiệu buồn ngủ. Vui lòng tấp vào nơi an toàn và nghỉ ngơi."* lặp mỗi ~10 giây kèm rung liên tục `800ms / 400ms`, hiển thị màn hình `PHÁT HIỆN BUỒN NGỦ` → bấm **`XÁC NHẬN CẢNH BÁO`** → âm thanh và rung dừng tức thời.
5. **Kết thúc chuyến đi & Thống kê Oracle:** Bấm *"Kết thúc chuyến"* → xem `TripSummaryScreen`, mở tab **Lịch sử**, **Cảnh báo**, và **Phân tích** chứng minh dữ liệu đã lưu bền vững vào Oracle Database.

---

## 3. Dọn dẹp sau demo

```powershell
.\scripts\stop-system.ps1
```
*(Thêm `-IncludeOracle` nếu muốn tắt luôn container Oracle để giải phóng RAM.)*
