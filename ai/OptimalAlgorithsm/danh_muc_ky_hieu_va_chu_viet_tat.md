# KẾT QUẢ KIỂM TRA VÀ CẬP NHẬT DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT

## I. BÁO CÁO KIỂM TRA DANH MỤC HIỆN CÓ

Qua rà soát toàn bộ nội dung từ **Mở đầu** đến **Chương 6** của tệp `BCCK1_C31_1_da_chen_trich_nguon_2.docx`, phần **DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT** hiện tại mới chỉ có **15 chữ viết tắt** và **chưa có phần ký hiệu toán học**. Cụ thể có các điểm cần xử lý như sau:

1. **Ba chữ viết tắt có trong danh mục nhưng KHÔNG xuất hiện trong nội dung chính của báo cáo:**
   * **`ADB`** *(Android Debug Bridge)*: Không xuất hiện trong bất kỳ chương nào của tài liệu.
   * **`DMS`** *(Driver Monitoring System)*: Không xuất hiện trong văn bản (bài viết dùng tên *Driver Guardian* và *DriverMonitoringEngine*).
   * **`NCHW`**: Không xuất hiện nguyên chuỗi `NCHW` trong văn bản (ở Hình 4.6 dùng ký hiệu `(B*T, 128, H, W)` và `(B, T, 96, H, W)`). Ngoài ra, mục này hiện mới ghi câu mô tả tiếng Việt mà chưa có diễn giải đầy đủ tiếng Anh (*Number of samples, Channels, Height, Width*).
   * *Khuyến nghị:* Nên **lược bỏ** 3 mục trên nếu không đưa vào nội dung chính (theo đúng quy chuẩn học thuật: danh mục chỉ liệt kê các chữ viết tắt thực sự xuất hiện trong bài). Trường hợp nhóm dự định bổ sung phần thực nghiệm triển khai có nhắc tới `ADB`, `DMS`, `NCHW`, có thể giữ lại theo mục ghi chú bên dưới.

2. **Hai điểm chưa đồng nhất giữa bảng viết tắt và nội dung văn bản:**
   * **`POM`**: Trong bảng viết tắt hiện ghi *Percentage of Open Mouth*, nhưng tại Mục 3.2.2 trong bài viết là *percentage of mouth opening*. Nên thống nhất theo một cách diễn đạt (ví dụ: *Percentage of Mouth Opening*).
   * **`UL-DD` / `ULLD`**: Tiêu đề mục tập dữ liệu đang ghi `Tập dữ liệu ULLD` và `VBDDD, SUST-DDD, ULLD`, nhưng trong nội dung đoạn văn lại viết đúng chuẩn là `UL-DD`. Nhóm nên sửa lại tiêu đề trong Word từ `ULLD` thành `UL-DD` cho đồng bộ.

3. **Thiếu số lượng lớn chữ viết tắt kỹ thuật và toàn bộ ký hiệu toán học:**
   * Báo cáo sử dụng hơn **60 thuật ngữ viết tắt** khác xuyên suốt các chương (AI, CNN, GRU, LSTM, ConvGRU, FPS, FFT, PnP, SQPnP, SVM, EM, C2f, CIB, C2fCIB, SCDown, SPPF, C2fPSA, PAFPN, DFL, SiLU, PSO, CMDPSOFS, NSPSOFS, GWO, IBGWO4, MOHHO, KSS, VBDDD, SUST-DDD, UL-DD, UTA-RLDD, HTTP/HTTPS, JSON, RGBA, OAuth, SHA-256, SQL, ERD, v.v.) nhưng chưa được đưa vào danh mục.
   * Tên mục là **DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT** nhưng hiện hoàn toàn chưa liệt kê các **ký hiệu toán học** trọng tâm dùng trong Chương 2, 3, 4 và 5.

---

## II. DANH MỤC CÁC KÝ HIỆU VÀ CHỮ VIẾT TẮT (BẢN HOÀN CHỈNH ĐỂ DÁN VÀO WORD)

*(Bảng dưới đây giữ đúng cấu trúc 2 cột tương thích với bảng hiện có trong tài liệu Word, đã sắp xếp theo thứ tự bảng chữ cái A–Z và chỉ bao gồm các chữ viết tắt thực sự xuất hiện trong nội dung báo cáo.)*

### 1. Danh mục các chữ viết tắt

| Chữ viết tắt | Giải thích đầy đủ |
| :--- | :--- |
| **2D / 3D** | Two-Dimensional / Three-Dimensional (Hai chiều / Ba chiều) |
| **AES256-GCM** | Advanced Encryption Standard 256-bit – Galois/Counter Mode (Chuẩn mã hóa nâng cao 256-bit chế độ GCM) |
| **AES256-SIV** | Advanced Encryption Standard 256-bit – Synthetic Initialization Vector (Chuẩn mã hóa nâng cao 256-bit chế độ SIV) |
| **AI** | Artificial Intelligence (Trí tuệ nhân tạo) |
| **API** | Application Programming Interface (Giao diện lập trình ứng dụng) |
| **B.Acc** | Balanced Accuracy (Độ chính xác cân bằng) |
| **C2f** | Cross Stage Partial Bottleneck with 2 Convolutions (Khối tích chập tách–ghép hai nhánh kết hợp Bottleneck) |
| **C2fCIB** | Cross Stage Partial with Compact Inverted Blocks (Khối C2f tích hợp các khối CIB) |
| **C2fPSA** | Cross Stage Partial with Partial Self-Attention (Khối C2f tích hợp cơ chế tự chú ý riêng phần) |
| **CARLA** | Car Learning to Act (Nền tảng mô phỏng lái xe đô thị mã nguồn mở) |
| **CIB** | Compact Inverted Block (Khối tích chập nghịch đảo gọn nhẹ) |
| **CMDPSOFS** | Continuous Multi-Objective PSO with Tri-Group Mutation for Feature Selection (Thuật toán PSO đa mục tiêu liên tục kết hợp đột biến ba nhóm) |
| **CNN** | Convolutional Neural Network (Mạng nơ-ron tích chập) |
| **ConvGRU** | Convolutional Gated Recurrent Unit (Mạng hồi quy tích chập có cổng) |
| **DB** | Database (Cơ sở dữ liệu) |
| **DDL** | Data Definition Language (Ngôn ngữ định nghĩa dữ liệu) |
| **DFL** | Distribution Focal Loss (Khối giải mã phân phối tọa độ hộp giới hạn) |
| **DTO** | Data Transfer Object (Đối tượng truyền tải dữ liệu) |
| **EAR** | Eye Aspect Ratio (Tỷ lệ khung hình mắt) |
| **ERD** | Entity–Relationship Diagram (Sơ đồ thực thể – mối quan hệ) |
| **F1** | F1-Score (Điểm trung bình điều hòa giữa Precision và Recall) |
| **FFT** | Fast Fourier Transform (Biến đổi Fourier nhanh) |
| **FK** | Foreign Key (Khóa ngoại) |
| **FN** | False Negative (Âm tính giả) |
| **FP** | False Positive (Dương tính giả) |
| **FPR** | False Positive Rate (Tỷ lệ dương tính giả) |
| **FPS** | Frames Per Second (Số khung hình trên giây) |
| **FSM** | Finite State Machine (Máy trạng thái hữu hạn) |
| **GRU** | Gated Recurrent Unit (Đơn vị hồi quy có cổng) |
| **GWO** | Grey Wolf Optimizer (Thuật toán tối ưu hóa bầy sói xám) |
| **HMM** | Hidden Markov Model (Mô hình Markov ẩn) |
| **HTTP / HTTPS** | Hypertext Transfer Protocol / Hypertext Transfer Protocol Secure (Giao thức truyền tải siêu văn bản / bảo mật) |
| **IBGWO4** | Continuous Multi-Objective Hybrid GWO–PSO (Thuật toán lai đa mục tiêu liên tục GWO–PSO) |
| **Inf** | Infinity (Giá trị vô cùng) |
| **JSON** | JavaScript Object Notation (Định dạng trao đổi dữ liệu JSON) |
| **JWT** | JSON Web Token (Chuẩn mã thông báo xác thực JSON) |
| **KSS** | Karolinska Sleepiness Scale (Thang đo mức độ buồn ngủ Karolinska) |
| **LM** | Levenberg–Marquardt (Thuật toán tối ưu hóa phi tuyến Levenberg–Marquardt) |
| **LSTM** | Long Short-Term Memory (Mạng bộ nhớ dài–ngắn hạn) |
| **MAR** | Mouth Aspect Ratio (Tỷ lệ khung hình miệng) |
| **MOHHO** | Continuous Multi-Objective Harris Hawks Optimization (Thuật toán tối ưu hóa chim ưng Harris đa mục tiêu liên tục) |
| **NaN** | Not a Number (Giá trị không xác định số học) |
| **NSPSOFS** | Non-dominated Sorting Continuous Multi-Objective PSO for Feature Selection (Thuật toán PSO đa mục tiêu liên tục sắp xếp không trội) |
| **OAuth** | Open Authorization (Giao thức ủy quyền mở) |
| **ONNX** | Open Neural Network Exchange (Định dạng trao đổi mô hình mạng nơ-ron mở) |
| **P80** | Tiêu chí mí mắt che phủ từ $80\%$ diện tích đồng tử trở lên (trong chỉ số PERCLOS) |
| **P90** | 90th Percentile (Phân vị thứ 90) |
| **PAFPN** | Path Aggregation Feature Pyramid Network (Mạng tháp đặc trưng tổng hợp đường dẫn) |
| **PERCLOS** | Percentage of Eye Closure (Tỷ phần thời gian nhắm mắt) |
| **PK** | Primary Key (Khóa chính) |
| **PnP** | Perspective-n-Point (Bài toán ước lượng tư thế 3D từ $n$ cặp điểm tương ứng) |
| **POM** | Percentage of Mouth Opening (Tỷ phần thời gian mở miệng) |
| **PSO** | Particle Swarm Optimization (Thuật toán tối ưu hóa bầy đàn) |
| **R3D** | RGB 3D Video (Luồng video khuôn mặt màu 3D từ camera lập thể ZED 2) |
| **REST** | Representational State Transfer (Kiến trúc truyền tải trạng thái đại diện) |
| **RGB** | Red–Green–Blue (Không gian màu Đỏ – Lục – Lam) |
| **RGBA** | Red–Green–Blue–Alpha (Định dạng ảnh màu Đỏ – Lục – Lam kèm kênh độ trong suốt) |
| **RNG** | Random Number Generator (Bộ sinh số ngẫu nhiên) |
| **SCDown** | Spatial-Channel Decoupled Downsampling (Khối hạ mẫu tách biệt không gian và kênh) |
| **SDK** | Software Development Kit (Bộ công cụ phát triển phần mềm) |
| **SHA-256** | Secure Hash Algorithm 256-bit (Thuật toán băm bảo mật 256-bit) |
| **SiLU** | Sigmoid Linear Unit (Hàm kích hoạt tuyến tính Sigmoid) |
| **SPPF** | Spatial Pyramid Pooling – Fast (Gộp hình chóp không gian nhanh) |
| **SQL** | Structured Query Language (Ngôn ngữ truy vấn có cấu trúc) |
| **SQPnP** | Sequentially Quadratic Perspective-n-Point (Thuật toán giải bài toán PnP bậc hai tuần tự) |
| **SUST-DDD** | Real-Drive Dataset for Driver Drowsiness Detection (Tập dữ liệu lái xe thực tế phát hiện buồn ngủ) |
| **SVM** | Support Vector Machine (Máy vector hỗ trợ) |
| **TN** | True Negative (Âm tính thật) |
| **TP** | True Positive (Dương tính thật) |
| **UI** | User Interface (Giao diện người dùng) |
| **UL-DD** | Multimodal Driver Drowsiness Dataset (Tập dữ liệu đa phương thức phát hiện buồn ngủ) |
| **URL** | Uniform Resource Locator (Địa chỉ định vị tài nguyên thống nhất) |
| **UTA-RLDD** | University of Texas at Arlington Real-Life Drowsiness Dataset (Bộ dữ liệu video thực tế về tình trạng buồn ngủ của Đại học Texas tại Arlington) |
| **VBDDD** | Video-Based Driver Drowsiness Detection Dataset (Tập dữ liệu video buồng lái mô phỏng phát hiện buồn ngủ) |

> **Lưu ý tùy chọn (3 mục có trong bản cũ nhưng chưa xuất hiện trong nội dung chính):** Nếu nhóm có kế hoạch bổ sung nội dung đề cập tới các thuật ngữ sau trước khi nộp bài, hãy thêm lại vào đúng vị trí A–Z trong bảng trên:
> * **ADB**: Android Debug Bridge (Công cụ dòng lệnh gỡ lỗi và giao tiếp thiết bị Android)
> * **DMS**: Driver Monitoring System (Hệ thống giám sát người lái)
> * **NCHW**: Number of samples, Channels, Height, Width (Định dạng tensor sắp xếp thứ tự lô, kênh, chiều cao, chiều rộng)

---

### 2. Danh mục các ký hiệu toán học

| Ký hiệu | Ý nghĩa |
| :--- | :--- |
| $W = [a, b),\; T$ | Cửa sổ thời gian quan sát và thời lượng danh nghĩa của cửa sổ (giây) |
| $T_v(W),\; C(W)$ | Thời gian quan sát hợp lệ (giây) và độ phủ quan sát trong cửa sổ $W$ |
| $g$ | Khoảng ngắt tín hiệu tối đa cho phép giữa hai quan sát liên tiếp (giây) |
| $\lambda = (\pi, A, \mu, \sigma^2)$ | Bộ tham số của mô hình HMM gồm phân phối ban đầu $\pi$, ma trận chuyển trạng thái $A$, kỳ vọng $\mu$ và phương sai $\sigma^2$ |
| $\gamma_t(i),\; \xi_t(i,j)$ | Xác suất hậu nghiệm trạng thái và xác suất chuyển trạng thái ở bước E (thuật toán Baum–Welch) |
| $\eta$ | Hệ số học cập nhật trực tuyến của HMM (hoặc số mũ đột biến không đồng nhất trong CMDPSOFS) |
| $b_0,\; b_1,\; \theta_{80}$ | Mốc tham chiếu mắt mở, mốc tham chiếu đóng mắt và ngưỡng đóng sâu $80\%$ dùng ước lượng $\text{PERCLOS}_{\text{EAR}}$ |
| $D_{\text{blink},90}(W),\; F_{\text{blink}}(W)$ | Phân vị $90\%$ thời lượng nháy mắt (ms) và tần suất nháy mắt (lần/phút) trong cửa sổ $W$ |
| $F_{\text{yawn}}(W)$ | Tần suất sự kiện ngáp trong cửa sổ $W$ (lần/phút) |
| $K,\; R,\; t$ | Ma trận nội tại camera, ma trận quay và vector tịnh tiến trong ước lượng tư thế đầu 3D (PnP) |
| $\Delta\theta_t$ | Góc tư thế đầu tương đối (Pitch, Yaw, Roll) sau khi hiệu chuẩn tư thế trung tính (độ) |
| $E_{\text{reproj}}$ | Sai số tái chiếu (reprojection error) dùng kiểm tra chất lượng nghiệm PnP |
| $D_{\text{nod},\max}(W),\; F_{\text{nod}}(W)$ | Thời lượng gật đầu hợp lệ lớn nhất (giây) và tần suất gật đầu (lần/phút) trong cửa sổ $W$ |
| $R_{\text{over}}(W)$ | Tỷ lệ thời gian tư thế đầu vượt ngưỡng cho phép trong cửa sổ $W$ ($\%$) |
| $f_{\text{dom}},\; \Delta f$ | Tần số trội của chuyển động đầu theo phổ Fourier và độ phân giải tần số (Hz) |
| $x_j,\; U_j,\; z_j$ | Giá trị đặc trưng gốc thứ $j$, cận trên kỹ thuật và giá trị chuẩn hóa trên đoạn $[0, 1]$ |
| $w_j,\; T_{\text{cls}}$ | Trọng số của đặc trưng thứ $j$ và ngưỡng phân loại nhị phân trong bài toán tối ưu hợp nhất |
| $c_{j,0},\; c_{j,1},\; c_{j,2}$ | Bộ 3 điểm điều khiển đa thức Bernstein bậc hai trong hàm hợp nhất `physical_quadratic` |
| $P,\; G,\; D$ | Kích thước quần thể, tổng số thế hệ và số chiều không gian biến quyết định trong các thuật toán tối ưu |
| $\omega,\; c_1,\; c_2,\; V_{\max}$ | Hệ số quán tính, hệ số học nhận thức, hệ số học xã hội và giới hạn vận tốc của PSO |
| $F_1$ | Mặt Pareto không bị trội thứ nhất (First non-dominated front) |
| $\alpha,\; \beta,\; \delta$ | Ba cá thể sói đầu đàn trong thuật toán GWO (riêng $\alpha, \beta$ ở Chương 4 còn ký hiệu trọng số nhánh vật lý và nhánh hành vi) |
| $E,\; \text{Lévy}(\beta, s)$ | Năng lượng thoát của con mồi và phân phối bước nhảy Lévy (thuật toán Mantegna) trong MOHHO |