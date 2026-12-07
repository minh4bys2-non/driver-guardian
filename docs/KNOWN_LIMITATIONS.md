# KNOWN LIMITATIONS & SCOPE SEPARATION — DRIVER GUARDIAN

Tài liệu này ghi nhận trung thực các giới hạn kỹ thuật hiện tại và phân tách rõ ràng 3 phạm vi nghiệm thu khác nhau.

---

## 1. Phân biệt rõ 3 phạm vi nghiệm thu

| Phạm vi | Trạng thái | Ý nghĩa |
|---|---|---|
| **1. Nghiệm thu AI Interface & Runtime Integration** | **PASS** | Model `drowsy_classifier_fp32.onnx` nạp đúng hợp đồng tensor (`video: UINT8`, `p4_old: FLOAT32`, `prob: FLOAT32 [1,2]`, `p4_features: FLOAT32`), parity `0.0` so với Desktop, chạy ổn định trên ARM64 Snapdragon 680 không `SIGSEGV`/memory leak. |
| **2. Nghiệm thu Chức năng Hệ thống & Cảnh báo** | **PASS** | Google Auth thật, Full Driving Session → FastAPI → Oracle (`client_event_id` idempotency), Persistent Voice/Siren/Vibration Alert lặp mỗi 10s, Offline Recovery sau kill app, History & Analytics đều PASS trên Samsung Galaxy A05s thật. |
| **3. Chất lượng dự đoán AI (Accuracy / F1 / Recall / Calibration)** | **OUT OF SCOPE (Bàn giao nhóm AI)** | Chất lượng phân loại buồn ngủ thực tế, hiệu chuẩn xác suất và tối ưu trọng số Fusion thuộc phạm vi nhóm nghiên cứu AI (`AI_TEAM_HANDOVER.md`). |

---

## 2. Giới hạn kỹ thuật đã xác minh thực nghiệm

1. **Tần suất suy luận ONNX trên Galaxy A05s (~0.486 – 0.495 Hz — KHÔNG tuyên bố đạt 1.0 Hz):**
   - Trên bản `a443067` (`15m 36s` = `936s`): `455` lượt ONNX FP32 (`455 / 936 = 0.486 Hz`), độ trễ trung bình `1,263.22 ms` (`P95 = 1,322.21 ms`).
   - Trên bản cuối `c7ba4b1` (`15m 22s` = `922s`): `456` lượt ONNX FP32 (**`456 / 922 = 0.495 Hz`**), độ trễ trung bình `1,185.22 ms` (`P50 = 1,188.43 ms`, `P95 = 1,222.06 ms`, `max = 1,292.23 ms`, `0` timeout).
   - Đây là giới hạn phần cứng tự nhiên của ONNX FP32 CPU trên Snapdragon 680 (`enableXnnpack = false` để tránh `SIGSEGV`). Trong cửa sổ đo 15 phút (`30` mẫu @ 30s), bộ nhớ duy trì ổn định trong khoảng `Total PSS 361.4 → 394.5 MB` (max `417.6 MB`) và `Native Heap 80.0 → 90.5 MB` (max `106.7 MB`), không có crash/ANR (chưa kiểm chứng rò rỉ bộ nhớ dài hạn nhiều giờ).
2. **Tự động đồng bộ offline khi mạng phục hồi không cần restart app:**
   - Hiện tại `flushOfflineEvents()` chạy tự động khi `DrivingSessionViewModel.refresh()` hoàn tất (mở app / vào lại màn hình) hoặc khi người dùng bấm `"Kiểm tra & Đồng bộ lại"` trên `SystemInfoScreen`; chưa có `ConnectivityManager.NetworkCallback` nền để tự flush tức thời ngay khi Wi-Fi/4G vừa bật lại mà không có tương tác UI.
3. **Xung đột cổng `8000` trên Samsung Galaxy A05s:**
   - Tiến trình hệ thống trên SM-A057F chiếm sẵn `0.0.0.0:8000`; môi trường USB dev/demo sử dụng cổng `adb reverse tcp:8001 tcp:8000` (đã tự động hóa trong `scripts/start-system.ps1`).
3. **Production Release Signing Keystore (`PENDING`):**
   - Chưa có keystore production được cấp phép; bản Release hiện xuất ra dạng `app-release-unsigned.apk` (đã khóa cứng `ENABLE_DEMO_BYPASS = false`, đủ 2 model AI).
4. **Cơ chế Timeout ONNX (`Post-Inference Detection`):**
   - `OnnxDrowsinessInferenceEngine` phát hiện vượt ngưỡng `1500 ms` sau khi `OrtSession.run()` trả về (chưa dùng native `RunOptions.setTerminate(true)` để hủy giữa chừng nhằm bảo toàn an toàn bộ nhớ JNI).
5. **Các vấn đề chất lượng AI bàn giao nhóm AI (`AI_TEAM_HANDOVER.md`):**
   - Thiên lệch xác suất cao (`0.98–0.99`) trên khung hình tĩnh/OOD của model FP32 hiện hành.
   - `FusionConfig.DEFAULT_CANDIDATE_VECTOR[7]` (`neuralnetwork_score`) vẫn giữ `0.0` (chưa thay đổi theo yêu cầu giữ nguyên thuật toán AI).
   - `LazyHeadMotionWindow` xóa bộ đệm 60s khi mất mặt 1 khung hình; `FitnessEvaluator.kt` dùng ngưỡng `w >= 0.5` so với `w > 0.0` ở Python.
   - FP16 (`FLOAT16` I/O), INT8 (chậm hơn `4.45×` trên x86_64) và nhánh nghiên cứu `demoGCN` không thuộc phạm vi phát hành hiện tại.
