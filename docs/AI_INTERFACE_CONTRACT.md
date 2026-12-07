# AI INTERFACE CONTRACT — DRIVER GUARDIAN

Tài liệu hợp đồng giao diện **Black-Box AI** đã xác minh trực tiếp từ file model ONNX thật (`drowsy_classifier_fp32.onnx`) và mã nguồn sản phẩm (`OnnxNeuralClassifier.kt`, `DrowsinessAiContract.kt`, `DriverMonitoringEngine.kt`).

---

## 1. Hợp đồng Tensor ONNX FP32 (`drowsy_classifier_fp32.onnx`)

| Thuộc tính | Giá trị xác minh |
|---|---|
| **Asset Path (Debug & Release)** | `system/android/app/src/main/assets/drowsy_classifier_fp32.onnx` |
| **Kích thước / SHA-256** | `7,451,123 bytes` / `4BD7293EF06F4126026FE5972622A06131AEFD1C60A46247084E6F706CEA7FE2` |
| **Execution Provider** | `CPUExecutionProvider` (`enableXnnpack = false`, `intraOpNumThreads = 2`, `interOpNumThreads = 1`) |
| **Input 1 — `video`** | `tensor(uint8)` (`OnnxJavaType.UINT8`), shape `[num_frames, 3, 224, 224]` (RGB CHW `[0..255]`) |
| **Input 2 — `p4_old`** | `tensor(float)` (`FLOAT32`), shape `[num_old_frames, 128, 14, 14]` (tối đa `50` frames = `4.79 MB`) |
| **Output 1 — `prob`** | `tensor(float)` (`FLOAT32`), shape `[1, 2]` (`prob[0]=ALERT`, `prob[1]=DROWSY`, bắt buộc `isFinite()`) |
| **Output 2 — `p4_features`** | `tensor(float)` (`FLOAT32`), shape `[total_frames, 128, 14, 14]` (giữ `min(total_frames, 50)` khung mới nhất) |
| **Manifest bàn giao** | `system/android/app/src/main/assets/models/model_manifest.json` |

### MediaPipe Face Landmarker
- **Asset Path:** `system/android/app/src/main/assets/face_landmarker.task` (`3,758,596 bytes`, SHA-256 `64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF`).

---

## 2. Giao diện Black-Box trong Production Pipeline

- `DriverMonitoringEngine` chạy trực tiếp `OnnxDrowsinessInferenceEngine` (triển khai `DrowsinessInferenceEngine`).
- Toàn bộ 6 trạng thái `AiModelHealthStatus` (`NOT_INITIALIZED`, `LOADING`, `READY`, `TIMEOUT`, `UNAVAILABLE`, `ERROR`) được ánh xạ sang `NeuralRuntimeState` và hiển thị thực tế trên `PreTripCheckScreen` & `SystemInfoScreen`.
- **Cơ chế Timeout:** Post-inference latency detection (`> 1500 ms` đánh dấu `TIMEOUT` và tự phục hồi `READY` ở lượt hợp lệ kế tiếp; `OrtSession.run()` chạy native đồng bộ nên không cắt ngang thread để bảo vệ native heap).
- **Cách thay model mới từ nhóm AI:** Xuất file `.onnx` đúng hợp đồng trên, đặt vào `system/android/app/src/main/assets/`, cập nhật `DEFAULT_MODEL_SHA256` & `model_manifest.json`, chạy `testDebugUnitTest` + `OnnxRuntimeInstrumentedTest`.
