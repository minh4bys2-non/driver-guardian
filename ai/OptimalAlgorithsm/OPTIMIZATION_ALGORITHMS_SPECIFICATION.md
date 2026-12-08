# Tài Liệu Đặc Tả Kỹ Thuật: Thuật Toán Tối Ưu, Pipeline & Kết Quả Thực Nghiệm (`TrainingSystem`)

> **Dự án**: Driver Guardian — Hệ thống giám sát và cảnh báo tài xế buồn ngủ đa phương thức  
> **Phạm vi**: Toàn bộ các thuật toán tối ưu hóa đa mục tiêu, hàm mục tiêu, pipeline thực nghiệm và kết quả các phiên chạy trong [TrainingSystem](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem)  
> **Chuẩn dữ liệu hiện hành**: `physical_v1` (8 đặc trưng đầu vào trong $[0, 1]$)

---

## Mục Lục

1. [Tổng Quan Kiến Trúc `TrainingSystem`](#1-tổng-quan-kiến-trúc-trainingsystem)
   - [1.1. Danh mục các module nguồn](#11-danh-mục-các-module-nguồn)
   - [1.2. Kiến trúc luồng dữ liệu tổng thể](#12-kiến-trúc-luồng-dữ-liệu-tổng-thể)
2. [Đặc Tả Bài Toán Tối Ưu & 4 Hàm Fitness (`fitnessFunction.py`)](#2-đặc-tả-bài-toán-tối-ưu--4-hàm-fitness-fitnessfunctionpy)
   - [2.1. Không gian đặc trưng đầu vào & kiểm định schema](#21-không-gian-đặc-trưng-đầu-vào--kiểm-định-schema)
   - [2.2. Không gian biến quyết định](#22-không-gian-biến-quyết-định)
   - [2.3. Công thức 4 hàm tổng hợp điểm (`score`) & phân loại nhị phân](#23-công-thức-4-hàm-tổng-hợp-điểm-score--phân-loại-nhị-phân)
   - [2.4. Hàm mục tiêu 2 chiều, quy tắc phạt & bộ chỉ số phân loại](#24-hàm-mục-tiêu-2-chiều-quy-tắc-phạt--bộ-chỉ-số-phân-loại)
3. [Hạ Tầng Đa Mục Tiêu Dùng Chung (Pareto Infrastructure)](#3-hạ-tầng-đa-mục-tiêu-dùng-chung-pareto-infrastructure)
   - [3.1. Quan hệ trội Pareto (`dominates`)](#31-quan-hệ-trội-pareto-dominates)
   - [3.2. Khoảng cách chen chúc (`crowding_distance`)](#32-khoảng-cách-chen-chúc-crowding_distance)
   - [3.3. Sắp xếp không bị trội (`pareto_order`)](#33-sắp-xếp-không-bị-trội-pareto_order)
   - [3.4. Kho lưu trữ Pareto (`ParetoArchive` & `MOHHOArchive`)](#34-kho-lưu-trữ-pareto-paretoarchive--mohhoarchive)
4. [Đặc Tả Chi Tiết 4 Thuật Toán Tối Ưu](#4-đặc-tả-chi-tiết-4-thuật-toán-tối-ưu)
   - [4.1. `CMDPSOFS` — Continuous Multi-Objective PSO with Tri-Group Mutation](#41-cmdpsofs--continuous-multi-objective-pso-with-tri-group-mutation)
   - [4.2. `NSPSOFS` — Non-dominated Sorting Continuous Multi-Objective PSO](#42-nspsofs--non-dominated-sorting-continuous-multi-objective-pso)
   - [4.3. `IBGWO4` — Continuous Multi-Objective Hybrid GWO–PSO](#43-ibgwo4--continuous-multi-objective-hybrid-gwopso)
   - [4.4. `MOHHO` — Continuous Multi-Objective Harris Hawks Optimization](#44-mohho--continuous-multi-objective-harris-hawks-optimization)
   - [4.5. Bảng đối chiếu tổng hợp 4 thuật toán](#45-bảng-đối-chiếu-tổng-hợp-4-thuật-toán)
5. [Đặc Tả Pipeline Thực Nghiệm & Đánh Giá (`engine.py`, `RunLogger`, `summary.py`)](#5-đặc-tả-pipeline-thực-nghiệm--đánh-giá-enginepy-runlogger-summarypy)
   - [5.1. Chia tập cô lập theo đối tượng (`split_dataset`)](#51-chia-tập-cô-lập-theo-đối-tượng-split_dataset)
   - [5.2. Chọn mô hình trên Validation & Đánh giá mù trên Test](#52-chọn-mô-hình-trên-validation--đánh-giá-mù-trên-test)
   - [5.3. Đặc tả các tệp đầu ra & công cụ tổng hợp (`summary.py`)](#53-đặc-tả-các-tệp-đầu-ra--công-cụ-tổng-hợp-summarypy)
6. [Kết Quả Thực Nghiệm Theo Từng Phiên (Phiên 1, Phiên 2, Phiên 3)](#6-kết-quả-thực-nghiệm-theo-từng-phiên-phiên-1-phiên-2-phiên-3)
   - [6.1. Tổng quan thông số 3 phiên chạy](#61-tổng-quan-thông-số-3-phiên-chạy)
   - [6.2. Kết quả Phiên 1 (`v1` — `drowsiness_physical_30.jsonl`, 2,281 mẫu)](#62-kết-quả-phiên-1-v1--drowsiness_physical_30jsonl-2281-mẫu)
   - [6.3. Kết quả Phiên 2 (`_2` — `drowsiness_physical_30.jsonl`, 2,144 mẫu)](#63-kết-quả-phiên-2-_2--drowsiness_physical_30jsonl-2144-mẫu)
   - [6.4. Kết quả Phiên 3 (`_3` — `drowsiness_physical_60_visual.jsonl`, 978 mẫu)](#64-kết-quả-phiên-3-_3--drowsiness_physical_60_visualjsonl-978-mẫu)
   - [6.5. Tổng hợp xếp hạng & so sánh xuyên phiên](#65-tổng-hợp-xếp-hạng--so-sánh-xuyên-phiên)

---

## 1. Tổng Quan Kiến Trúc `TrainingSystem`

`TrainingSystem` thực hiện bài toán **học trọng số hợp nhất đặc trưng và ngưỡng phân loại** trên dữ liệu đã trích xuất sẵn từ `DataSystem` (dạng JSONL) mà không huấn luyện lại mạng `CNN–ConvGRU`. Toàn bộ quá trình tối ưu được đóng gói trong một pipeline chuẩn hóa, cô lập hoàn toàn theo người lái (*subject-disjoint*), chọn mô hình trên tập `validation` và đánh giá duy nhất một lần trên tập `test`.

### 1.1. Danh mục các module nguồn

| Tệp nguồn | Vai trò chính | Thành phần cốt lõi |
| :--- | :--- | :--- |
| [fitnessFunction.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py) | Nạp & kiểm định JSONL, 4 hàm hợp nhất điểm, đánh giá mục tiêu và metrics | `FEATURES`, `load_jsonl`, `Fitness`, `classification_metrics`, `selection_key` |
| [cmdpsofs.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py) | Hạ tầng Pareto dùng chung, hệ thống ghi log và thuật toán CMDPSOFS | `dominates`, `crowding_distance`, `ParetoArchive`, `Particle`, `RunLogger`, `CMDPSOFSConfig`, `CMDPSOFS` |
| [NSPSOFS.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/NSPSOFS.py) | Thuật toán NSPSOFS (leader nội quần thể, chọn lọc $\mu + \mu$) | `NSPSOFSConfig`, `NSPSOFSLogger`, `NSPSOFS` |
| [IBGWO4.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/IBGWO4.py) | Sắp xếp Pareto theo front và thuật toán lai ghép GWO–PSO | `pareto_order`, `IBGWO4Config`, `IBGWO4Logger`, `IBGWO4` |
| [MOHHO.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py) | Kho lưu trữ Roulette và thuật toán săn mồi Harris Hawks đa mục tiêu | `Hawk`, `MOHHOArchive`, `MOHHOConfig`, `MOHHOLogger`, `MOHHO` |
| [engine.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/engine.py) | Điều phối chia dữ liệu theo subject, tối ưu, chọn mô hình và báo cáo test | `split_dataset`, `score_candidates`, `run_experiment` |
| [summary.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/summary.py) | Gom kết quả `validation_metrics` theo từng phiên thành `summary*.json` | `parse_run_version`, `collect_summaries`, `write_summaries` |
| [metaheuristic.py](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/metaheuristic.py) | Tệp giữ chỗ *(hiện đang trống, 0 byte)* | Chưa triển khai lớp cơ sở trừu tượng; 4 optimizer giao tiếp qua duck typing với `engine.run_experiment()` |

### 1.2. Kiến trúc luồng dữ liệu tổng thể

```mermaid
flowchart TD
    JSONL["Dữ liệu JSONL từ DataSystem<br/>(8 đặc trưng [0,1] + nhãn + metadata)"] --> Load["fitnessFunction.load_jsonl()<br/>Kiểm tra schema, encoding, SHA-256"]
    Load --> Split["engine.split_dataset()<br/>Chia 60% / 20% / 20% theo subject_id<br/>(UTA-RLDD / ULDD / subject_id)"]

    Split -->|"X_train, y_train"| Opt["Optimizer (run)<br/>CMDPSOFS / NSPSOFS / IBGWO4 / MOHHO"]
    Opt -->|"Đánh giá ứng viên"| Fit["Fitness.predict() + Fitness.evaluate()<br/>weighted_mean | noisy_or | cooccurrence | physical_quadratic"]
    Fit -->|"F(x) = [1 - Recall, 1 - Precision]"| Opt
    Opt -->|"Tạo log mỗi generation"| Logs["generation_log.jsonl, population_log.jsonl<br/>pareto_archive.jsonl, 6 biểu đồ PNG"]

    Opt -->|"Archive cuối"| ValSel["engine.score_candidates()<br/>Chấm Archive + constant_0 + constant_1 trên Validation"]
    Split -->|"X_val, y_val"| ValSel
    ValSel -->|"max theo (balanced_accuracy, f1)"| Best["Đóng băng 1 mô hình duy nhất<br/>(candidate hoặc constant_0/1)"]

    Best -->|"Dự đoán 1 lần duy nhất"| TestEval["Đánh giá Held-out Test + Baselines"]
    Split -->|"X_test, y_test"| TestEval
    TestEval --> EvalJSON["evaluation.json"]

    EvalJSON --> Summary["summary.py<br/>Gom validation_metrics theo phiên<br/>-> output/summary/summary[_N].json"]
```

---

## 2. Đặc Tả Bài Toán Tối Ưu & 4 Hàm Fitness (`fitnessFunction.py`)

### 2.1. Không gian đặc trưng đầu vào & kiểm định schema

Mỗi mẫu $i \in \{1, \dots, N\}$ trong ma trận $X \in [0, 1]^{N \times 8}$ (`float32`) gồm đúng **8 đặc trưng** theo thứ tự cố định trong [`FEATURES`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L6-L15), kèm nhãn nhị phân $y_i \in \{0, 1\}$ (`int8`, với `1` là trạng thái buồn ngủ / *drowsy*, `0` là tỉnh táo / *alert*):

| Chỉ số cột $j$ | Tên đặc trưng (`FEATURES[j-1]`) | Nguồn gốc tín hiệu | Miền giá trị hợp lệ |
| :---: | :--- | :--- | :---: |
| $1$ | `blink_frequency` | Tần suất chớp mắt (Nhánh vật lý) | $[0, 1]$ |
| $2$ | `blink_duration` | Thời lượng chớp mắt (Nhánh vật lý) | $[0, 1]$ |
| $3$ | `perclos` | Tỷ lệ phần trăm thời gian nhắm mắt (Nhánh vật lý) | $[0, 1]$ |
| $4$ | `yawn_frequency` | Tần suất ngáp (Nhánh vật lý) | $[0, 1]$ |
| $5$ | `nod_duration` | Thời lượng gật đầu (Nhánh vật lý) | $[0, 1]$ |
| $6$ | `nod_frequency` | Tần suất gật đầu (Nhánh vật lý) | $[0, 1]$ |
| $7$ | `dominant_head_motion_frequency` | Tần số chuyển động đầu chủ đạo qua FFT (Nhánh vật lý) | $[0, 1]$ |
| $8$ | `neuralnetwork_score` | Xác suất lớp *drowsy* từ mô hình `CNN–ConvGRU` | $[0, 1]$ |

Hàm [`load_jsonl`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L29-L94) áp đặt các ràng buộc nghiêm ngặt trước khi đưa dữ liệu vào tối ưu:
- Bỏ qua dòng trống; từ chối tập rỗng hoặc bất kỳ dòng sai cú pháp JSON / sai schema (ném `ValueError` kèm số dòng, không âm thầm bỏ qua).
- `label` phải là số nguyên `int` thuộc $\{0, 1\}$ (không ![img.png](img.png)nhận `bool` hay `float`).
- Mỗi giá trị đặc trưng phải là scalar số (`int` hoặc `float`, từ chối `bool`, chuỗi số, `NaN`, `Inf`) và thỏa $X_{i,j} \in [0, 1]$.
- `feature_encoding` phải đồng nhất trên toàn bộ file, thuộc một trong 4 giá trị: `"scale_v1"` (mặc định nếu thiếu trường), `"risk_v1"`, `"risk_v2"`, hoặc `"physical_v1"`.
- Nếu `feature_encoding == "physical_v1"`, mọi bản ghi bắt buộc phải có cùng cặp `(normalization_id, normalization_scales)` hợp lệ, trong đó `normalization_id` là chuỗi hex SHA-256 dài 64 ký tự và `normalization_scales` là dictionary có đúng 8 khóa khớp `FEATURES` với các giá trị hữu hạn dương ($> 0$).

### 2.2. Không gian biến quyết định

Mỗi cá thể ứng viên (*candidate*) là một vector thực liên tục $\mathbf{x} \in [0, 1]^D$ (`float32`):

1. **Cấu hình tiêu chuẩn ($D = 9$)** — áp dụng cho `weighted_mean`, `noisy_or`, `cooccurrence` ([`_candidate`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L143-L153)):
   $$\mathbf{x} = \big[\underbrace{w_1, w_2, \dots, w_8}_{\mathbf{w} \in [0,1]^8},\; \underbrace{T_{\text{cls}}}_{\in [0,1]}\big]$$
   Mọi đặc trưng có $w_j > 0$ đều tham gia tính điểm; trọng số $w_j = 0$ loại bỏ hoàn toàn đóng góp của đặc trưng $j$. Chỉ số `num_features` và `selected_features` chỉ phục vụ thống kê các chiều có $w_j > 0$, **không** có ngưỡng cắt chọn đặc trưng (ví dụ $w_j > 0.5$) và **không** tham gia hàm mục tiêu hay xếp hạng chọn mô hình.

2. **Cấu hình đường cong bậc hai ($D = 33$)** — dành riêng cho `physical_quadratic` ([`_quadratic_candidate`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L184-L190)):
   $$\mathbf{x} = \big[\underbrace{w_1, \dots, w_8}_{\mathbf{w} \in [0,1]^8},\; T_{\text{cls}} \in [0,1],\; \underbrace{c_{1,0}, c_{1,1}, c_{1,2}, \dots, c_{8,0}, c_{8,1}, c_{8,2}}_{C \in [0,1]^{8 \times 3}}\big]$$
   Mỗi đặc trưng $j \in \{1, \dots, 8\}$ có bộ 3 điểm điều khiển $(c_{j,0}, c_{j,1}, c_{j,2}) \in [0, 1]^3$ định nghĩa một đa thức Bernstein bậc hai $r_j(u)$ cho phép học quan hệ đồng biến, nghịch biến, hình chữ $\cup$ hoặc hình chữ $\cap$.

### 2.3. Công thức 4 hàm tổng hợp điểm (`score`) & phân loại nhị phân

Gọi $z_{i,j} = X_{i,j} \cdot w_j$ với mẫu $i \in \{1, \dots, N\}$ và đặc trưng $j \in \{1, \dots, 8\}$. Với trường hợp thoái hóa $\sum_{j=1}^8 w_j = 0$ (tức $\forall j,\, w_j = 0$), cả 4 hàm đều trả về $\text{score}_i = 0$ và $\hat{y}_i = 0$ với mọi mẫu $i$. Khi $\exists j,\, w_j > 0$:

| Phương pháp (`method`) | $D$ | Công thức tính `score(i)` trong [`Fitness`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L155-L200) | Đặc tính hình học / ngữ nghĩa |
| :--- | :---: | :--- | :--- |
| **`weighted_mean`** | $9$ | $\displaystyle s_i = \frac{\sum_{j=1}^8 X_{i,j} w_j}{\sum_{j=1}^8 w_j}$ | Trung bình cộng có trọng số tuyến tính trong $[0, 1]$. |
| **`noisy_or`** | $9$ | $\displaystyle s_i = 1 - \prod_{j=1}^8 (1 - X_{i,j} w_j)$ | Cộng hưởng kiểu cổng OR xác suất: chỉ cần một hoặc vài tín hiệu mạnh sẽ kéo score lên gần $1$. |
| **`cooccurrence`** | $9$ | Sắp tăng $z_{i,(1)} \le \dots \le z_{i,(8)}$; đặt $a = z_{i,(8)},\; b = z_{i,(7)}$:<br>$\displaystyle s_i = a + (1 - a) \cdot a \cdot b$ | Giữ tín hiệu mạnh nhất $a$ và khuếch đại khi đồng thời có tín hiệu mạnh thứ hai $b$; nhiều tín hiệu yếu không cộng dồn. Khi chỉ 1 trọng số $>0$ thì $b=0 \Rightarrow s_i = a$. |
| **`physical_quadratic`** | $33$ | Với $u = X_{i,j}$, tính đáp ứng Bernstein bậc 2:<br>$\displaystyle r_j(u) = c_{j,0}(1-u)^2 + 2 c_{j,1} u(1-u) + c_{j,2} u^2$<br>$\displaystyle s_i = \operatorname{clip}\!\left(\frac{\sum_{j=1}^8 w_j\, r_j(X_{i,j})}{\sum_{j=1}^8 w_j},\; 0,\; 1\right)$ | Tổng có trọng số các đường cong phi tuyến đơn biến bị chặn trên $[0,1]$ (ví dụ $[0,0.5,1] \to u$, $[1,0.5,0] \to 1-u$, $[1,0,1] \to \cup$, $[0,1,0] \to \cap$). |

Quy tắc phân loại nhị phân tại [`Fitness.predict`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L202-L212):
$$\hat{y}_i(\mathbf{x}) = \begin{cases} 1 & \text{nếu } \exists j \in \{1..8\}: w_j > 0 \;\land\; s_i(\mathbf{x}) \ge T_{\text{cls}}, \\ 0 & \text{ngược lại.} \end{cases}$$

### 2.4. Hàm mục tiêu 2 chiều, quy tắc phạt & bộ chỉ số phân loại

Từ ma trận nhầm lẫn (*confusion matrix*) trên tập đánh giá:
$$\text{TP} = \sum_{i=1}^N \mathbb{I}(\hat{y}_i = 1 \land y_i = 1), \quad \text{TN} = \sum_{i=1}^N \mathbb{I}(\hat{y}_i = 0 \land y_i = 0), \quad \text{FP} = \sum_{i=1}^N \mathbb{I}(\hat{y}_i = 1 \land y_i = 0), \quad \text{FN} = \sum_{i=1}^N \mathbb{I}(\hat{y}_i = 0 \land y_i = 1)$$

Các chỉ số phân loại trong [`classification_metrics`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L97-L120) (quy ước mẫu số bằng $0$ trả về `0.0`):
$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}, \qquad \text{FPR} = \frac{\text{FP}}{\text{TN} + \text{FP}}$$
$$\text{Balanced Accuracy} = \frac{\text{Recall} + \text{Specificity}}{2}, \qquad \text{F1} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}, \qquad \text{Accuracy} = \frac{\text{TP} + \text{TN}}{N}$$
Ngoài ra còn ghi nhận `predicted_positive = TP + FP` và cờ `constant_prediction = (TP + FP) in (0, N)` để nhận diện mô hình suy biến luôn đoán một lớp.

Bài toán tối ưu hóa 2 mục tiêu (tối thiểu hóa đồng thời) được định nghĩa trong [`Fitness.evaluate`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/fitnessFunction.py#L215-L236) và `_evaluate()` của 4 optimizer:
$$\min_{\mathbf{x} \in [0, 1]^D} \mathbf{F}(\mathbf{x}) = \begin{cases} \big[\, 1.0,\; 1.0 \,\big]^\top & \text{nếu } \forall j \in \{1..8\},\; w_j = 0 \quad \text{(vector phạt tối đa)}, \\[6pt] \big[\, 1.0 - \text{Recall}(\mathbf{x}),\; 1.0 - \text{Precision}(\mathbf{x}) \,\big]^\top & \text{ngược lại.} \end{cases}$$

---

## 3. Hạ Tầng Đa Mục Tiêu Dùng Chung (Pareto Infrastructure)

### 3.1. Quan hệ trội Pareto (`dominates`)

Định nghĩa tại [`cmdpsofs.dominates`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py#L19-L21) cho bài toán tối thiểu hóa 2 mục tiêu $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$:
$$\mathbf{a} \prec \mathbf{b} \iff \big(\forall k \in \{1, 2\},\; a_k \le b_k\big) \;\land\; \big(\exists k \in \{1, 2\},\; a_k < b_k\big)$$

### 3.2. Khoảng cách chen chúc (`crowding_distance`)

Định nghĩa tại [`cmdpsofs.crowding_distance`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py#L24-L42) cho tập $n$ vector mục tiêu $O \in \mathbb{R}^{n \times m}$ ($m=2$):
- Nếu $n = 0$: trả về mảng rỗng; nếu $n \le 2$: trả về $\mathbf{d} = [+\infty, \dots, +\infty] \in \mathbb{R}^n$.
- Nếu $n > 2$: khởi tạo $d_i = 0$ (`float64`) cho $i = 1, \dots, n$. Với từng trục mục tiêu $j \in \{1, \dots, m\}$:
  1. Sắp xếp chỉ số theo thứ tự tăng dần giá trị mục tiêu trên trục $j$: $\pi = \operatorname{argsort}(O_{:, j})$.
  2. Tính biên độ $\Delta_j = O_{\pi(n), j} - O_{\pi(1), j}$. Nếu $\Delta_j \le 10^{-12}$ (mục tiêu hằng số trên trục $j$), bỏ qua trục này để không làm sai lệch khoảng cách.
  3. Gán vô cực cho hai điểm biên: $d_{\pi(1)} \leftarrow +\infty$, $d_{\pi(n)} \leftarrow +\infty$.
  4. Với các điểm ở giữa $k \in \{2, \dots, n - 1\}$:
     $$d_{\pi(k)} \leftarrow d_{\pi(k)} + \frac{O_{\pi(k+1), j} - O_{\pi(k-1), j}}{\Delta_j}$$
- Ép kiểu kết quả về `float32`.

### 3.3. Sắp xếp không bị trội (`pareto_order`)

Định nghĩa tại [`IBGWO4.pareto_order`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/IBGWO4.py#L64-L79), dùng chung cho cả `IBGWO4` và `NSPSOFS`:
1. Dựng ma trận trội nhị phân $M \in \{0, 1\}^{N \times N}$ với $M_{u,v} = 1 \iff \mathbf{F}_u \prec \mathbf{F}_v$.
2. Tính số cá thể trội mỗi điểm $v$: $c_v = \sum_{u=1}^N M_{u,v}$.
3. Lặp khi còn phần tử có $c_v = 0$ (mặt Pareto hiện tại $F$):
   - Tính `crowding_distance` cục bộ trên $O[F]$.
   - Sắp xếp $F$ theo `crowding_distance` **giảm dần** (dùng `np.argsort(-distance, kind="stable")`) và nối vào danh sách thứ tự kết quả `order`.
   - Đánh dấu đã xét ($c_v \leftarrow -1$ với $v \in F$) và trừ số lượng trội từ $F$ cho các phần tử còn lại ($c \leftarrow c - \sum_{u \in F} M_{u, :}$).

### 3.4. Kho lưu trữ Pareto (`ParetoArchive` & `MOHHOArchive`)

Lớp [`ParetoArchive`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py#L86-L156) quản lý tập nghiệm không bị trội với kích thước tối đa `max_size` (mặc định `100`):

1. **Cập nhật (`update`)**:
   - Gộp các nghiệm mới vào archive hiện tại.
   - **Khử trùng lặp vị trí**: làm tròn vector quyết định tới `decimals = 8` (`np.round(all_positions, decimals=8)`) và giữ bản ghi đầu tiên cho mỗi vị trí duy nhất.
   - **Lọc không bị trội**: loại bỏ mọi nghiệm bị một nghiệm khác trong tập hợp trội theo `dominates`.
   - **Cắt tỉa (`_truncate`)**: trong khi $|A| > \text{max\_size}$, tính lại `crowding_distance` của $A$; nếu tồn tại điểm có khoảng cách hữu hạn, xóa điểm có `crowding_distance` hữu hạn nhỏ nhất (ưu tiên giữ các điểm biên $+\infty$); ngược lại xóa phần tử cuối cùng.
2. **Chọn leader từ archive (`select_leader`)**:
   - **Đấu giải nhị phân (`ParetoArchive.select_leader` — dùng bởi `CMDPSOFS`, `IBGWO4`)**: nếu $|A| = 1$ trả về `A[0]`; ngược lại bốc ngẫu nhiên không hoàn lại 2 chỉ số $a, b \in A$ và chọn phần tử có `crowding_distance` lớn hơn (`cd[a] >= cd[b]`).
   - **Bánh xe Roulette (`MOHHOArchive.select_leader` — dùng bởi `MOHHO`)** ([`MOHHO.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py#L68-L78)): thay các giá trị `cd = +inf` bằng trọng số biên ưu tiên $w_{\text{bound}} = 2.0 \cdot \max(\max(\text{finite\_cd}),\; 1.0)$, kẹp dưới $w_i = \max(\text{cd}_i, 10^{-12})$, và bốc ngẫu nhiên theo phân phối $p_i = \frac{w_i}{\sum_k w_k}$.

---

## 4. Đặc Tả Chi Tiết 4 Thuật Toán Tối Ưu

Quy ước chung cho vòng đời chạy (`run()`) của cả 4 thuật toán:
- Tham số `generations` ($G$) **bao gồm cả thế hệ khởi tạo** (`generation = 0`). Do đó, vòng lặp chạy `for generation in range(G)` thực hiện:
  - `generation = 0`: Chỉ khởi tạo quần thể (`_initialize`), cập nhật archive, ghi log.
  - `generation = 1, ..., G - 1` (gồm $G - 1$ bước cập nhật): Gọi `_step()`, ghi log quần thể, ghi log thế hệ, in tiến độ.
- Mọi biến vị trí được kẹp trong siêu lập phương đơn vị $[0, 1]^D$ (`float32`).

---

### 4.1. `CMDPSOFS` — Continuous Multi-Objective PSO with Tri-Group Mutation

Triển khai tại [`cmdpsofs.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py#L45-L504).

#### Tham số cấu hình (`CMDPSOFSConfig`)

| Tham số | Kiểu & Ràng buộc | Mặc định trong lớp | Mặc định `__main__` | Mô tả |
| :--- | :--- | :---: | :---: | :--- |
| `population_size` ($P$) | `int >= 1` | `50` | `50` | Số hạt (particle) trong bầy |
| `generations` ($G$) | `int >= 1` | `100` | `100` | Tổng số mốc thế hệ (1 khởi tạo + 99 bước cập nhật) |
| `dimensions` ($D$) | `int in {9, 33}` | `33` | `33` | Số chiều ứng viên (phải khớp `fitness_method`) |
| `inertia` ($\omega$) | `float >= 0` | `0.729` | `0.729` | Hệ số quán tính vận tốc |
| `cognitive` ($c_1$) | `float >= 0` | `1.49445` | `1.49445` | Hệ số học từ `pbest` |
| `social` ($c_2$) | `float >= 0` | `1.49445` | `1.49445` | Hệ số học từ `leader` trong `ParetoArchive` |
| `velocity_limit` ($V_{\max}$) | `float >= 0` | `0.20` | `0.20` | Giới hạn biên độ vận tốc $[-V_{\max}, V_{\max}]$ |
| `archive_size` | `int >= 1` | `100` | `100` | Sức chứa tối đa của `ParetoArchive` |
| `nonuniform_b` ($b$) | `float > 0` | `5.0` | `5.0` | Tham số độ dốc suy giảm cho đột biến không đồng nhất |
| `seed` | `int` | `42` | `42` | Hạt giống bộ sinh số ngẫu nhiên `np.random.default_rng` |

> [!NOTE]
> Trong mã nguồn hiện tại, `CMDPSOFSConfig.dimensions` có giá trị mặc định là `33` (khớp với `FITNESS_METHOD = "physical_quadratic"` trong block `__main__`). Khi chạy với `weighted_mean`, `noisy_or` hoặc `cooccurrence`, cần truyền tường minh `dimensions=9`.

#### Biểu diễn & Cơ chế cập nhật mỗi bước (`generation` $t \in \{1, \dots, G-1\}$)

Mỗi hạt $i \in \{0, \dots, P-1\}$ lưu [`Particle`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py#L77-L83): $(\mathbf{x}_i, \mathbf{v}_i, \mathbf{F}_i, \mathbf{pbest}_i, \mathbf{F}^{\text{pbest}}_i)$.

1. **Khởi tạo (`generation = 0`)**:
   $$\mathbf{x}_i^{(0)} \sim \mathcal{U}(0, 1)^D, \qquad \mathbf{v}_i^{(0)} \sim \mathcal{U}(-V_{\max}, V_{\max})^D$$
   Đánh giá $\mathbf{F}_i^{(0)}$, gán $\mathbf{pbest}_i = \mathbf{x}_i^{(0)}$, $\mathbf{F}^{\text{pbest}}_i = \mathbf{F}_i^{(0)}$, cập nhật `ParetoArchive`.

2. **Cập nhật PSO tuần tự cho từng hạt $i$** ([`_step`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/cmdpsofs.py#L461-L484)):
   - Chọn $\mathbf{g}_i$ bằng `archive.select_leader(rng)` (đấu giải nhị phân theo `crowding_distance`).
   - Sinh $\mathbf{r}_1, \mathbf{r}_2 \sim \mathcal{U}(0, 1)^D$ và cập nhật:
     $$\mathbf{v}_i^{(t)} = \operatorname{clip}\!\Big(\omega \mathbf{v}_i^{(t-1)} + c_1 \mathbf{r}_1 \odot (\mathbf{pbest}_i - \mathbf{x}_i^{(t-1)}) + c_2 \mathbf{r}_2 \odot (\mathbf{g}_i - \mathbf{x}_i^{(t-1)}),\; -V_{\max},\; V_{\max}\Big)$$
     $$\tilde{\mathbf{x}}_i^{(t)} = \operatorname{clip}\!\big(\mathbf{x}_i^{(t-1)} + \mathbf{v}_i^{(t)},\; 0,\; 1\big)$$

3. **Đột biến 3 nhóm (`_mutate`)** theo chỉ số hạt `i % 3`:
   - **Nhóm 0 (`i % 3 == 0`)**: Không đột biến, $\mathbf{x}_i^{(t)} = \tilde{\mathbf{x}}_i^{(t)}$.
   - **Nhóm 1 (`i % 3 == 1` — Đột biến đồng nhất)**: Chọn ngẫu nhiên 1 chiều $d \sim \mathcal{U}\{0, \dots, D-1\}$ và thay thế $x_{i,d}^{(t)} \sim \mathcal{U}(0, 1)$.
   - **Nhóm 2 (`i % 3 == 2` — Đột biến không đồng nhất)**: Chọn ngẫu nhiên 1 chiều $d \sim \mathcal{U}\{0, \dots, D-1\}$, tính tiến độ $p = \frac{t}{\max(G - 1, 1)}$ và số mũ $\eta = (1 - p)^b$. Sinh $r, u \sim \mathcal{U}(0, 1)$:
     $$x_{i,d}^{(t)} = \begin{cases} \tilde{x}_{i,d}^{(t)} + (1 - \tilde{x}_{i,d}^{(t)})(1 - r^{\eta}) & \text{nếu } u < 0.5, \\ \tilde{x}_{i,d}^{(t)} - \tilde{x}_{i,d}^{(t)}(1 - r^{\eta}) & \text{nếu } u \ge 0.5, \end{cases}$$
     sau đó kẹp lại vào $[0, 1]$.

4. **Đánh giá & Cập nhật `pbest` (`_update_pbest`)**:
   - Đánh giá $\mathbf{F}_i^{(t)} = \text{evaluate}(\mathbf{x}_i^{(t)})$.
   - Nếu $\mathbf{F}_i^{(t)} \prec \mathbf{F}^{\text{pbest}}_i$: thay thế $\mathbf{pbest}_i \leftarrow \mathbf{x}_i^{(t)}$.
   - Nếu không bên nào trội ($\mathbf{F}_i^{(t)} \nprec \mathbf{F}^{\text{pbest}}_i \land \mathbf{F}^{\text{pbest}}_i \nprec \mathbf{F}_i^{(t)}$): thay thế với xác suất $0.5$.
   - Nếu bị `pbest` trội: giữ nguyên `pbest`.

5. **Cập nhật Archive cuối thế hệ**: Nạp toàn bộ $P$ hạt mới vào `ParetoArchive`.

#### Sơ đồ luồng `CMDPSOFS`

```mermaid
flowchart TD
    Init["t = 0: Khởi tạo P hạt (x, v), đánh giá, nạp ParetoArchive"] --> Loop{"t < G ?"}
    Loop -- Có --> ForP["Với mỗi hạt i = 0..P-1"]
    ForP --> Leader["Chọn leader từ ParetoArchive<br/>(Crowding-Distance Binary Tournament)"]
    Leader --> PSO["Cập nhật vận tốc v & vị trí x<br/>Kẹp [-V_max, V_max] và [0, 1]"]
    PSO --> Mod{"i mod 3"}
    Mod -- "0" --> Eval["Đánh giá F(x)"]
    Mod -- "1" --> Unif["Uniform Mutation trên 1 chiều"] --> Eval
    Mod -- "2" --> NonUnif["Non-uniform Mutation trên 1 chiều"] --> Eval
    Eval --> Pbest["Cập nhật pbest<br/>(Trội chặt: thay; Hòa: p=0.5)"]
    Pbest --> NextP{"Hết P hạt?"}
    NextP -- Chưa --> ForP
    NextP -- Xong --> Arch["Cập nhật ParetoArchive(P hạt mới)"]
    Arch --> Log["Ghi log & t = t + 1"] --> Loop
    Loop -- Không --> End["Trả về ParetoArchive cuối"]
```

#### Mã giả & Ngân sách đánh giá

```text
Algorithm CMDPSOFS(Fitness, y_train, config):
  Initialize P particles with x ~ U(0,1)^D, v ~ U(-V_max, V_max)^D
  Evaluate all particles; set pbest = x; Archive.update(population)
  for t = 1 to G - 1:
    for i = 0 to P - 1:
      leader = Archive.select_leader()          // binary tournament by crowding distance
      v[i] = clip(w*v[i] + c1*r1*(pbest[i]-x[i]) + c2*r2*(leader-x[i]), -V_max, V_max)
      x_new = clip(x[i] + v[i], 0, 1)
      if i % 3 == 1: x_new = uniform_mutation(x_new)
      elif i % 3 == 2: x_new = nonuniform_mutation(x_new, t)
      x[i] = x_new; obj[i] = evaluate(x[i])
      update_pbest(particle[i])                 // strict dominate OR 0.5 coin flip on tie
    Archive.update(population)
  return Archive
```

- **Số lượt đánh giá (`evaluations`)**: Chính xác bằng $P \times G$ (với $P=50, G=100$: **$5,000$ lượt**).

---

### 4.2. `NSPSOFS` — Non-dominated Sorting Continuous Multi-Objective PSO

Triển khai tại [`NSPSOFS.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/NSPSOFS.py#L30-L204). Khác biệt cốt lõi với `CMDPSOFS` nằm ở việc **chọn leader trực tiếp từ mặt Pareto thứ nhất của quần thể hiện tại**, **cập nhật `pbest` theo trội chặt**, và **chọn lọc sinh tồn $(\mu + \mu)$**.

#### Tham số cấu hình (`NSPSOFSConfig`)

| Tham số | Kiểu & Ràng buộc | Mặc định trong lớp | Mặc định `__main__` | Mô tả |
| :--- | :--- | :---: | :---: | :--- |
| `population_size` ($P$) | `int >= 1` | `50` | `50` | Kích thước quần thể giữ lại mỗi thế hệ |
| `generations` ($G$) | `int >= 1` | `100` | `100` | Tổng số mốc thế hệ |
| `dimensions` ($D$) | `int in {9, 33}` | `9` | `33` | Số chiều ứng viên |
| `inertia` ($\omega$) | `float >= 0` | `0.729` | `0.729` | Hệ số quán tính |
| `cognitive` ($c_1$) | `float >= 0` | `1.49445` | `1.49445` | Hệ số nhận thức (`pbest`) |
| `social` ($c_2$) | `float >= 0` | `1.49445` | `1.49445` | Hệ số xã hội (`leader`) |
| `velocity_limit` ($V_{\max}$) | `float >= 0` | `0.20` | `0.20` | Biên độ tối đa vận tốc |
| `archive_size` | `int >= 1` | `100` | `100` | Kích thước `ParetoArchive` *(chỉ phục vụ báo cáo)* |
| `leader_fraction` ($\rho$) | `float in (0, 1]` | `0.20` | `0.20` | Tỷ lệ phần trăm top nghiệm ít chen chúc nhất trên $F_1$ được làm leader |
| `seed` | `int` | `42` | `42` | Hạt giống RNG |

#### Cơ chế từng bước (`_step`)

1. **Xây dựng tập leader từ quần thể hiện tại (`_leaders`)** ([`NSPSOFS.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/NSPSOFS.py#L138-L149)):
   - Tìm các chỉ số thuộc mặt không bị trội thứ nhất $F_1$ trong quần thể hiện tại.
   - **Hoán vị ngẫu nhiên $F_1$** (`front = rng.permutation(front)`) trước khi tính `crowding_distance` và sắp xếp giảm dần (`kind="stable"`) nhằm bảo đảm khi nhiều nghiệm cùng có `crowding_distance = +inf` (hoặc bằng nhau), mọi nghiệm đều có cơ hội ngang nhau trở thành leader.
   - Chọn tập ứng viên leader gồm $K = \max(1,\; \lceil |F_1| \cdot \rho \rceil)$ cá thể đầu tiên.

2. **Sinh quần thể con (`_child`)** ([`NSPSOFS.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/NSPSOFS.py#L151-L173)):
   - Với mỗi hạt cha `parent`, bốc ngẫu nhiên đều 1 `leader` từ tập $K$ leader vừa chọn.
   - Cập nhật vận tốc & vị trí PSO (giống `CMDPSOFS`, **không** có bước đột biến).
   - Đánh giá $\mathbf{F}_{\text{child}}$.
   - **Cập nhật `pbest` nghiêm ngặt**: chỉ thay thế `pbest` khi $\mathbf{F}_{\text{child}} \prec \mathbf{F}^{\text{pbest}}_{\text{parent}}$ (trội chặt; trường hợp hòa không thay thế).

3. **Cập nhật Archive & Chọn lọc sinh tồn $(\mu + \mu)$** ([`_step`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/NSPSOFS.py#L175-L184)):
   - Gộp `candidates = parents + children` ($2P$ cá thể).
   - Cập nhật `ParetoArchive` từ `candidates` *(chỉ dùng để lưu lịch sử phục vụ log/validation, không tham gia chọn leader)*.
   - Xếp hạng toàn bộ $2P$ cá thể bằng `pareto_order` (ưu tiên mặt Pareto thấp hơn, sau đó `crowding_distance` lớn hơn) và giữ lại $P$ cá thể đứng đầu cho thế hệ kế tiếp.

#### Sơ đồ luồng `NSPSOFS`

```mermaid
flowchart TD
    Init["t = 0: Khởi tạo P hạt, đánh giá, cập nhật ParetoArchive (báo cáo)"] --> Loop{"t < G ?"}
    Loop -- Có --> Front1["Tìm mặt F1 của quần thể hiện tại<br/>Hoán vị F1 -> Crowding Distance giảm dần"]
    Front1 --> TopK["Lấy top K = max(1, ceil(|F1| * leader_fraction)) leaders"]
    TopK --> Offspring["Với mỗi hạt cha: chọn ngẫu nhiên 1 trong K leaders<br/>Cập nhật PSO -> Sinh P hạt con -> Đánh giá"]
    Offspring --> StrictPbest["Cập nhật pbest chỉ khi trội chặt"]
    StrictPbest --> Merge["Gộp 2P ứng viên = Cha + Con"]
    Merge --> Arch["Cập nhật ParetoArchive (chỉ phục vụ báo cáo)"]
    Arch --> Sort["pareto_order(2P) -> Giữ P hạt đứng đầu"]
    Sort --> Log["Ghi log & t = t + 1"] --> Loop
    Loop -- Không --> End["Trả về ParetoArchive cuối"]
```

#### Mã giả & Ngân sách đánh giá

```text
Algorithm NSPSOFS(Fitness, y_train, config):
  Initialize P particles with x ~ U(0,1)^D, v ~ U(-V_max, V_max)^D
  Evaluate all particles; set pbest = x; Archive.update(particles)
  for t = 1 to G - 1:
    F1 = nondominated_indices(particles)
    F1 = random_permutation(F1)
    leaders = top ceil(|F1| * leader_fraction) of F1 sorted by descending crowding_distance
    children = []
    for parent in particles:
      leader = uniform_choice(leaders)
      v_c = clip(w*parent.v + c1*r1*(parent.pbest-parent.x) + c2*r2*(leader-parent.x), -V_max, V_max)
      x_c = clip(parent.x + v_c, 0, 1)
      obj_c = evaluate(x_c)
      pbest_c = (x_c, obj_c) if dominates(obj_c, parent.pbest_obj) else parent.pbest
      children.append(Particle(x_c, v_c, obj_c, pbest_c))
    candidates = particles + children           // size 2P
    Archive.update(candidates)                  // reporting only
    order = pareto_order(candidates)
    particles = [candidates[i] for i in order[:P]]
  return Archive
```

- **Số lượt đánh giá (`evaluations`)**: Chính xác bằng $P \times G$ (với $P=50, G=100$: **$5,000$ lượt**).

---

### 4.3. `IBGWO4` — Continuous Multi-Objective Hybrid GWO–PSO

Triển khai tại [`IBGWO4.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/IBGWO4.py#L29-L219). Kết hợp hai pha nối tiếp trong mỗi bước cập nhật: săn mồi bầy sói (GWO) theo 3 cá thể đứng đầu $\alpha, \beta, \delta$, sau đó tinh chỉnh bằng PSO, và chọn lọc tinh hoa $(3\mu \to \mu)$.

#### Tham số cấu hình (`IBGWO4Config`)

| Tham số | Kiểu & Ràng buộc | Mặc định trong lớp | Mặc định `__main__` | Mô tả |
| :--- | :--- | :---: | :---: | :--- |
| `population_size` ($P$) | `int >= 3` | `50` | `50` | Bắt buộc $\ge 3$ để chọn đủ 3 sói đầu đàn $(\alpha, \beta, \delta)$ |
| `generations` ($G$) | `int >= 1` | `100` | `100` | Tổng số mốc thế hệ |
| `dimensions` ($D$) | `int in {9, 33}` | `9` | `9` | Số chiều ứng viên |
| `inertia` ($\omega$) | `float >= 0` | `0.729` | `0.729` | Hệ số quán tính cho pha PSO |
| `cognitive` ($c_1$) | `float >= 0` | `1.49445` | `1.49445` | Hệ số nhận thức cho pha PSO |
| `social` ($c_2$) | `float >= 0` | `1.49445` | `1.49445` | Hệ số xã hội cho pha PSO |
| `velocity_limit` ($V_{\max}$) | `float >= 0` | `0.20` | `0.20` | Giới hạn vận tốc pha PSO |
| `archive_size` | `int >= 1` | `100` | `100` | Sức chứa `ParetoArchive` |
| `seed` | `int` | `42` | `42` | Hạt giống RNG |

#### Cơ chế từng bước (`_step`, với `generation` $t \in \{1, \dots, G-1\}$)

1. **Pha 1 — Grey Wolf Optimizer (`gwo_population`)** ([`IBGWO4.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/IBGWO4.py#L169-L183)):
   - Xếp hạng quần thể cha `parents` theo `pareto_order` và trích 3 cá thể đầu tiên làm ma trận đầu đàn $L = [\mathbf{x}_\alpha,\; \mathbf{x}_\beta,\; \mathbf{x}_\delta]^\top \in [0, 1]^{3 \times D}$.
   - Tính hệ số suy giảm tuyến tính $a$ giảm từ $2.0$ (tại $t=1$) về $0.0$ (tại $t = G - 1$):
     $$a(t) = 2.0 \cdot \left(1.0 - \frac{t - 1}{\max(G - 2,\; 1)}\right)$$
   - Với mỗi cá thể cha $\mathbf{x}_i \in \text{parents}$, sinh độc lập hai ma trận ngẫu nhiên cho cả 3 đầu đàn và cả $D$ chiều:
     $$A_{k,d} = 2 a(t) \cdot r_{1, k, d} - a(t), \qquad C_{k,d} = 2 \cdot r_{2, k, d}, \qquad r_1, r_2 \sim \mathcal{U}(0, 1)^{3 \times D}$$
     $$\mathbf{x}_i^{\text{GWO}} = \operatorname{clip}\!\left(\frac{1}{3} \sum_{k \in \{\alpha, \beta, \delta\}} \Big(L_k - A_k \odot |C_k \odot L_k - \mathbf{x}_i|\Big),\; 0,\; 1\right)$$
   - Đánh giá $\mathbf{x}_i^{\text{GWO}}$, kế thừa vận tốc `parent.velocity`, và cập nhật `pbest` qua `_child` (nếu trội chặt thì thay; nếu không bên nào trội thì thay với xác suất $0.5$).
   - Cập nhật `ParetoArchive` bằng `gwo_population`.

2. **Pha 2 — PSO Refinement (`pso_population`)** ([`IBGWO4.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/IBGWO4.py#L184-L195)):
   - Với từng cá thể `wolf` trong `gwo_population`:
     - Chọn `leader` từ `ParetoArchive` bằng đấu giải nhị phân (`select_leader`).
     - Cập nhật vận tốc PSO (dùng `wolf.velocity`, `wolf.pbest_position`, `wolf.position` vừa sinh ở Pha 1) và kẹp trong $[-V_{\max}, V_{\max}]$.
     - Tính $\mathbf{x}_i^{\text{PSO}} = \operatorname{clip}(\mathbf{x}_i^{\text{GWO}} + \mathbf{v}_i^{\text{PSO}}, 0, 1)$, đánh giá, cập nhật `pbest` tương tự `_child`.

3. **Chọn lọc tinh hoa $(3\mu \to \mu)$** ([`IBGWO4.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/IBGWO4.py#L196-L199)):
   - Gộp 3 quần thể: `candidates = parents + gwo_population + pso_population` (tổng $3P$ cá thể).
   - Cập nhật `ParetoArchive` từ `candidates`.
   - Sắp xếp $3P$ cá thể theo `pareto_order` và chọn $P$ cá thể đứng đầu làm quần thể thế hệ mới.

#### Sơ đồ luồng `IBGWO4`

```mermaid
flowchart TD
    Init["t = 0: Khởi tạo P sói, đánh giá, nạp ParetoArchive"] --> Loop{"t < G ?"}
    Loop -- Có --> Leaders["pareto_order(parents) -> Chọn alpha, beta, delta"]
    Leaders --> Decay["Tính a = 2 * (1 - (t - 1) / max(G - 2, 1))"]
    Decay --> GWO["Pha 1 (GWO): Mỗi sói cập nhật quanh alpha, beta, delta<br/>Đánh giá + cập nhật pbest -> gwo_population (P cá thể)"]
    GWO --> Arch1["ParetoArchive.update(gwo_population)"]
    Arch1 --> PSO["Pha 2 (PSO): Mỗi cá thể GWO chọn leader từ Archive<br/>Cập nhật vận tốc & vị trí -> Đánh giá + pbest -> pso_population (P cá thể)"]
    PSO --> Merge["Gộp 3P = parents + gwo_population + pso_population"]
    Merge --> Arch2["ParetoArchive.update(3P)"]
    Arch2 --> Select["pareto_order(3P) -> Giữ lại P cá thể đứng đầu"]
    Select --> Log["Ghi log & t = t + 1"] --> Loop
    Loop -- Không --> End["Trả về ParetoArchive cuối"]
```

#### Mã giả & Ngân sách đánh giá

```text
Algorithm IBGWO4(Fitness, y_train, config):
  Initialize P particles; evaluate; Archive.update(particles)
  for t = 1 to G - 1:
    order = pareto_order(parents)
    alpha, beta, delta = parents[order[0]], parents[order[1]], parents[order[2]]
    a = 2 * (1 - (t - 1) / max(G - 2, 1))
    gwo_pop = []
    for p in parents:
      A = 2*a*rand(3, D) - a; C = 2*rand(3, D)
      x_gwo = clip(mean_k(L[k] - A[k] * abs(C[k]*L[k] - p.x)), 0, 1)
      gwo_pop.append(_child(p, x_gwo, p.v))     // 1 evaluation + pbest update
    Archive.update(gwo_pop)
    pso_pop = []
    for wolf in gwo_pop:
      leader = Archive.select_leader()          // binary tournament
      v_pso = clip(w*wolf.v + c1*r1*(wolf.pbest-wolf.x) + c2*r2*(leader-wolf.x), -V_max, V_max)
      pso_pop.append(_child(wolf, wolf.x + v_pso, v_pso))   // 1 evaluation + pbest update
    candidates = parents + gwo_pop + pso_pop    // size 3P
    Archive.update(candidates)
    particles = candidates[pareto_order(candidates)[:P]]
  return Archive
```

- **Số lượt đánh giá (`evaluations`)**: Mỗi bước `_step` đánh giá $P$ cá thể GWO và $P$ cá thể PSO, do đó:
  $$\text{Evaluations} = P + 2P(G - 1) = P(2G - 1)$$
  Với $P=50, G=100$: chính xác **$9,950$ lượt**.

---

### 4.4. `MOHHO` — Continuous Multi-Objective Harris Hawks Optimization

Triển khai tại [`MOHHO.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py#L30-L225). Khác với 3 thuật toán dựa trên PSO, `MOHHO` không lưu vận tốc hay `pbest`; mỗi cá thể chỉ là [`Hawk(position, objectives)`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py#L62-L65) và sử dụng `MOHHOArchive` (chọn `rabbit` bằng roulette khoảng cách chen chúc).

#### Tham số cấu hình (`MOHHOConfig`)

| Tham số | Kiểu & Ràng buộc | Mặc định trong lớp | Mặc định `__main__` | Mô tả |
| :--- | :--- | :---: | :---: | :--- |
| `population_size` ($P$) | `int >= 1` | `50` | `50` | Số chim ưng trong đàn |
| `generations` ($G$) | `int >= 1` | `100` | `100` | Tổng số mốc thế hệ |
| `dimensions` ($D$) | `int in {9, 33}` | `9` | `9` | Số chiều ứng viên |
| `archive_size` | `int >= 1` | `100` | `100` | Sức chứa `MOHHOArchive` |
| `levy_beta` ($\beta$) | `float in (1, 2)` | `1.5` | `1.5` | Chỉ số mũ phân phối Lévy |
| `levy_scale` ($s$) | `float >= 0` | `0.01` | `0.01` | Hệ số tỉ lệ bước nhảy Lévy |
| `seed` | `int` | `42` | `42` | Hạt giống RNG |

#### Bước nhảy Lévy theo thuật toán Mantegna (`_levy`)

Tại khởi tạo [`MOHHO.__init__`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py#L119-L124) tính trước độ lệch chuẩn $\sigma_\beta$:
$$\sigma_\beta = \left(\frac{\Gamma(1 + \beta) \cdot \sin(\pi \beta / 2)}{\Gamma\!\left(\frac{1+\beta}{2}\right) \cdot \beta \cdot 2^{(\beta - 1)/2}}\right)^{1/\beta}$$
Khi gọi [`_levy()`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py#L148-L151), sinh $u \sim \mathcal{N}(0, \sigma_\beta^2)^D$, $v \sim \mathcal{N}(0, 1)^D$, kẹp $|v|$ tối thiểu $10^{-12}$:
$$\text{Lévy}(\beta, s) = s \cdot \frac{u}{\max(|v|,\; 10^{-12})^{1/\beta}}$$

#### Lịch trình năng lượng & 4 chiến lược di chuyển (`_step`, `_move`)

Tại thế hệ $t \in \{1, \dots, G-1\}$:
- Tính vị trí trung bình toàn đàn $\bar{\mathbf{x}} = \frac{1}{P}\sum_{i=1}^P \mathbf{x}_i$.
- Tính biên độ năng lượng giảm dần:
  $$E_{\text{scale}}(t) = 2.0 \cdot \left(1.0 - \frac{t - 1}{\max(G - 1,\; 1)}\right)$$
- Với từng con chim ưng $\mathbf{x}_i$:
  - Chọn con mồi $\mathbf{x}_{\text{rabbit}} \leftarrow \text{MOHHOArchive.select\_leader()}$ (roulette theo `crowding_distance`).
  - Sinh năng lượng thoát $E = E_{\text{scale}}(t) \cdot E_0$ với $E_0 \sim \mathcal{U}(-1, 1)$.
  - Thực thi hàm [`_move`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/MOHHO.py#L153-L190) gồm 4 trường hợp:

1. **Pha Thăm dò (Exploration — $|E| \ge 1.0$, 1 lần đánh giá)**:
   Sinh $q \sim \mathcal{U}(0, 1)$:
   $$\mathbf{x}_{\text{new}} = \begin{cases} \mathbf{x}_{\text{peer}} - r_1 \big|\mathbf{x}_{\text{peer}} - 2 r_2 \mathbf{x}_i\big| & \text{nếu } q \ge 0.5 \quad (\mathbf{x}_{\text{peer}} \text{ chọn ngẫu nhiên từ đàn}, r_1, r_2 \sim \mathcal{U}(0,1)), \\ \mathbf{x}_{\text{rabbit}} - \bar{\mathbf{x}} - r_3 r_4 & \text{nếu } q < 0.5 \quad (r_3, r_4 \sim \mathcal{U}(0,1)). \end{cases}$$
   Kẹp về $[0, 1]$, đánh giá, trả về `child` làm cá thể mới và nạp `child` vào danh sách `evaluated`.

2. **Pha Khai thác (Exploitation — $|E| < 1.0$)**:
   Sinh xác suất trốn thoát $r_{\text{esc}} \sim \mathcal{U}(0, 1)$ và lực nhảy $J = 2(1 - r_J)$ với $r_J \sim \mathcal{U}(0, 1)$:
   - **2a. Soft Besiege ($r_{\text{esc}} \ge 0.5 \;\land\; |E| \ge 0.5$, 1 lần đánh giá)**:
     $$\mathbf{x}_{\text{new}} = \mathbf{x}_{\text{rabbit}} - \mathbf{x}_i - E \big|J \mathbf{x}_{\text{rabbit}} - \mathbf{x}_i\big|$$
   - **2b. Hard Besiege ($r_{\text{esc}} \ge 0.5 \;\land\; |E| < 0.5$, 1 lần đánh giá)**:
     $$\mathbf{x}_{\text{new}} = \mathbf{x}_{\text{rabbit}} - E \big|\mathbf{x}_{\text{rabbit}} - \mathbf{x}_i\big|$$
   - **2c & 2d. Soft / Hard Besiege with Progressive Rapid Dives ($r_{\text{esc}} < 0.5$, 2 lần đánh giá)**:
     Chọn điểm tham chiếu $\mathbf{x}_{\text{target}} = \mathbf{x}_i$ nếu $|E| \ge 0.5$ (Soft dive) hoặc $\mathbf{x}_{\text{target}} = \bar{\mathbf{x}}$ nếu $|E| < 0.5$ (Hard dive). Tạo đồng thời 2 ứng viên thử nghiệm:
     $$\mathbf{y} = \mathbf{x}_{\text{rabbit}} - E \big|J \mathbf{x}_{\text{rabbit}} - \mathbf{x}_{\text{target}}\big|, \qquad \mathbf{z} = \mathbf{y} + \mathbf{r}_L \odot \text{Lévy}(\beta, s), \quad \mathbf{r}_L \sim \mathcal{U}(0, 1)^D$$
     Kẹp cả $\mathbf{y}, \mathbf{z}$ vào $[0, 1]$ và đánh giá cả hai thành `trials = [Y, Z]`.
     - **Chọn cá thể kế tiếp**: lập mặt không bị trội cục bộ trên tập 3 phần tử $\{\text{hawk}_{\text{parent}}, Y, Z\}$ và chọn ngẫu nhiên đều 1 phần tử từ mặt đó (bảo toàn tính đa mục tiêu, không dùng tổng vô hướng).
     - **Nạp Archive**: đưa **toàn bộ `trials`** (cả $Y$ và $Z$, kể cả khi chỉ một hoặc không phần tử nào được chọn làm `next_hawk`) vào danh sách `evaluated` để cập nhật `MOHHOArchive` cuối thế hệ.

#### Sơ đồ luồng `MOHHO`

```mermaid
flowchart TD
    Init["t = 0: Khởi tạo P hawks, đánh giá, nạp MOHHOArchive"] --> Loop{"t < G ?"}
    Loop -- Có --> Mean["Tính mean_position & energy_scale(t)"]
    Mean --> ForH["Với mỗi hawk i: chọn rabbit bằng Roulette từ MOHHOArchive<br/>E = energy_scale * U(-1, 1)"]
    ForH --> CheckE{"|E| >= 1.0 ?"}
    CheckE -- Có --> Exp["Thăm dò (q >= 0.5: peer | q < 0.5: rabbit - mean)<br/>1 evaluation -> child"]
    CheckE -- Không --> CheckEsc{"escape >= 0.5 ?"}
    CheckEsc -- Có --> Besiege{"|E| >= 0.5 ?"}
    Besiege -- Có --> Soft["Soft Besiege (1 eval)"]
    Besiege -- Không --> Hard["Hard Besiege (1 eval)"]
    CheckEsc -- Không --> Dive["Progressive Rapid Dives (target = x if |E|>=0.5 else mean)<br/>Sinh Y và Z = Y + rand * Levy -> 2 evals"]
    Dive --> LocalFront["Lọc mặt Pareto cục bộ trên {parent, Y, Z}<br/>Chọn ngẫu nhiên 1 phần tử cho thế hệ sau<br/>Đẩy cả [Y, Z] vào evaluated"]
    Exp --> Collect
    Soft --> Collect
    Hard --> Collect
    LocalFront --> Collect["Hết P hawks -> MOHHOArchive.update(evaluated)"]
    Collect --> Log["Ghi log & t = t + 1"] --> Loop
    Loop -- Không --> End["Trả về MOHHOArchive cuối"]
```

#### Ngân sách đánh giá biến thiên của `MOHHO`

Khác với 3 thuật toán trên có số lượt đánh giá cố định, mỗi hawk tại bước $t$ tiêu tốn **2 lượt đánh giá** nếu $|E| < 1.0$ và `escape < 0.5`, ngược lại tiêu tốn **1 lượt**. Do đó:
- Cận dưới tuyệt đối: $P \cdot G$ (khi không có bước dive nào); cận trên tuyệt đối: $P(2G - 1)$ (khi mọi bước đều dive).
- Với $E_{\text{scale}}(t) = 2\left(1 - \frac{t-1}{G-1}\right)$, xác suất $|E| < 1$ bằng $1$ khi $E_{\text{scale}}(t) \le 1$ (nửa sau quá trình) và bằng $\frac{1}{E_{\text{scale}}(t)}$ khi $E_{\text{scale}}(t) > 1$. Nhân với $\mathbb{P}(\text{escape} < 0.5) = 0.5$, kỳ vọng số lượt đánh giá với $P=50, G=100$ rơi vào khoảng **$\approx 7,000\text{–}7,150$ lượt** (khớp với giá trị quan sát thực tế $7,014\text{–}7,109$ trong 48 phiên chạy ở Chương 6).

---

### 4.5. Bảng đối chiếu tổng hợp 4 thuật toán

| Thuộc tính | `CMDPSOFS` | `NSPSOFS` | `IBGWO4` | `MOHHO` |
| :--- | :--- | :--- | :--- | :--- |
| **Cấu trúc cá thể** | `Particle(x, v, obj, pbest)` | `Particle(x, v, obj, pbest)` | `Particle(x, v, obj, pbest)` | `Hawk(x, obj)` |
| **Nguồn chọn Leader** | `ParetoArchive` | Mặt $F_1$ của **quần thể hiện tại** | GWO: top 3 `pareto_order` quần thể<br/>PSO: `ParetoArchive` | `MOHHOArchive` |
| **Chiến lược chọn Leader** | Binary Tournament (`crowding_distance`) | Hoán vị $F_1$, lấy top $\lceil \|F_1\| \cdot \rho \rceil$ theo `crowding_distance` giảm dần, chọn đều | GWO: 3 sói tốt nhất $(\alpha, \beta, \delta)$<br/>PSO: Binary Tournament | Roulette Wheel theo `crowding_distance` (ưu tiên biên $2 \times \max$) |
| **Toán tử biến đổi** | PSO + Đột biến 3 nhóm (`i % 3`: None / Uniform / Non-uniform) | PSO thuần túy (không đột biến) | Pha 1: GWO ($a: 2 \to 0$)<br/>Pha 2: PSO trên kết quả Pha 1 | Thăm dò ($|E| \ge 1$) + 4 chiến lược Bao vây + Bước nhảy Lévy Mantegna |
| **Cập nhật `pbest`** | Trội chặt; nếu hòa thay với $p = 0.5$ | **Chỉ** khi trội chặt | Trội chặt; nếu hòa thay với $p = 0.5$ (ở cả 2 pha) | Không dùng `pbest`; chọn ngẫu nhiên trên mặt Pareto cục bộ $\{x, Y, Z\}$ khi dive |
| **Chọn lọc thế hệ** | Thay thế trực tiếp toàn bộ $P$ hạt mới | $(\mu + \mu)$: `pareto_order` trên $2P$ (Cha + Con) | $(3\mu \to \mu)$: `pareto_order` trên $3P$ (Cha + GWO + PSO) | Thay thế trực tiếp $P$ cá thể mới sinh từ `_move` |
| **Vai trò của Archive** | Lưu nghiệm tốt nhất & cấp Leader | **Chỉ báo cáo**, không cấp Leader | Lưu nghiệm tốt nhất & cấp Leader cho pha PSO | Lưu mọi nghiệm/trial tốt nhất & cấp `rabbit` |
| **Độ phức tạp cập nhật/bước** | $O(P \cdot D + P \cdot N_{\text{eval}} + \|A\|^2)$ | $O(P \cdot D + P \cdot N_{\text{eval}} + P^2 + \|A\|^2)$ | $O(P \cdot D + P \cdot N_{\text{eval}} + P^2 + \|A\|^2)$ | $O(P \cdot D + P \cdot N_{\text{eval}} + \|A\|^2)$ |
| **Số lượt đánh giá ($P=50, G=100$)** | **$5,000$** (cố định $P \cdot G$) | **$5,000$** (cố định $P \cdot G$) | **$9,950$** (cố định $P(2G - 1)$) | **$\approx 7,014\text{–}7,109$** (biến thiên trong $[P G,\; P(2G-1)]$) |

---

## 5. Đặc Tả Pipeline Thực Nghiệm & Đánh Giá (`engine.py`, `RunLogger`, `summary.py`)

### 5.1. Chia tập cô lập theo đối tượng (`split_dataset`)

Hàm [`split_dataset`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/engine.py#L21-L94) bảo đảm **không có bất kỳ người lái (subject) hay video nào xuất hiện đồng thời ở hai tập** (ngăn chặn hoàn toàn rò rỉ dữ liệu từ các cửa sổ trượt 30s/60s cùng một người):

1. **Định danh nhóm (`group_by="subject"` mặc định)**:
   - Chuẩn hóa đường dẫn `source_video` (bắt buộc có trên mọi bản ghi).
   - Ưu tiên trường `subject_id` nếu được cung cấp (chuẩn hóa ID số như `1`, `"1"`, `"01"` về dạng `"01"` bằng `zfill(2)`).
   - Tự động suy xuất ID nếu thiếu `subject_id` cho hai bộ dữ liệu chuẩn:
     - **UTA-RLDD**: khớp mẫu `Fold\d+_part\d+/<subject_digits>/<video>` (dùng xuyên fold/part).
     - **ULDD**: khớp mẫu `<A-Z>/{A|D}/<A-Z>_(IR|L3D|R3D)_{A|D}` (gom chung mọi góc quay/nhãn của cùng 1 tài xế).
   - Nếu `subject_id` mâu thuẫn với đường dẫn UTA/ULDD hoặc một `source_video` gán cho 2 `subject_id` khác nhau, hệ thống lập tức ném `ValueError`.
   - Với dataset ngoài UTA/ULDD không có `subject_id`, phải chủ động truyền `group_by="video"` (hệ thống không tự rơi về chia ngẫu nhiên theo dòng).
2. **Phân chia 60% / 20% / 20% theo nhóm**:
   - Yêu cầu tối thiểu $5$ nhóm độc lập.
   - Hoán vị danh sách nhóm duy nhất bằng `np.random.default_rng(split_seed=42)` (tách biệt với `seed` của optimizer).
   - Số nhóm cho Validation và Test: $n_{\text{val}} = n_{\text{test}} = \max(1,\; \lfloor \text{round}(0.2 \cdot N_{\text{groups}}) \rfloor)$; phần còn lại ($\approx 60\%$) thuộc về Train.
   - Kiểm tra bắt buộc: cả 3 tập `train`, `validation`, `test` đều phải chứa đủ cả hai nhãn `0` và `1`. *(Lưu ý: do thời lượng video của mỗi subject khác nhau, tỷ lệ số dòng mẫu thực tế có thể lệch nhẹ so với 60/20/20 theo số nhóm).*

### 5.2. Chọn mô hình trên Validation & Đánh giá mù trên Test

Quy trình trong [`run_experiment`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/engine.py#L128-L238):

1. **Tối ưu mù**: Optimizer chỉ được truyền `(X[train], y[train])`.
2. **Chấm điểm Archive trên Validation (`score_candidates`)**:
   - Loại bỏ mọi ứng viên có toàn bộ 8 trọng số bằng 0 (`not (candidate[:8] > 0).any()`).
   - Đánh giá toàn bộ các ứng viên hợp lệ còn lại trong `ParetoArchive` cuối trên `(X[validation], y[validation])`.
   - Bổ sung **2 mô hình đối chứng hằng số**: `constant_0` (luôn đoán 0) và `constant_1` (luôn đoán 1) vào cùng danh sách cạnh tranh trên validation (balanced accuracy của mô hình hằng số là $0.50$).
3. **Quy tắc chọn mô hình (`selection_key`)**:
   $$\text{selected} = \arg\max_{r \in \text{ValCandidates} \cup \{\text{constant\_0},\; \text{constant\_1}\}} \Big(\text{balanced\_accuracy}(r),\; \text{f1}(r)\Big)$$
   Nếu hòa cả hai chỉ số, Python `max` giữ phần tử xuất hiện trước. `num_features` không tham gia xếp hạng.
4. **Đóng băng & Đánh giá Test**: Đóng băng `selected` rồi mới dự đoán đúng một lần trên `(X[test], y[test])`, đồng thời tính `test_baselines` (`constant_0` và `constant_1`) để kiểm chứng mô hình có thực sự vượt baseline trên dữ liệu chưa từng thấy hay không.

### 5.3. Đặc tả các tệp đầu ra & công cụ tổng hợp (`summary.py`)

Mỗi lần chạy tạo thư mục `output/<algorithm>/<algorithm>_<fitness>[_<version>]/` (tự động tăng hậu tố `_2`, `_3`, ... nếu thư mục đã tồn tại để bảo toàn kết quả phiên cũ):

| Tệp đầu ra | Nội dung & Quy tắc |
| :--- | :--- |
| `split.json` | Đường dẫn dữ liệu, `sha256`, `input_schema` (`features`, `feature_encoding`, `normalization_id`, `normalization_scales`), `group_by`, `split_seed`, danh sách `groups` và `sample_indices` của 3 tập. |
| `config.json` | Siêu tham số thuật toán (`config`), phạm vi đánh giá (`evaluation_scope`), quy tắc chọn mô hình (`selection_rule`), `n_samples` (train) và `n_samples_total`. |
| `population_log.jsonl` | Toàn bộ trạng thái quần thể ở mỗi mốc `generation` ($0 \dots G-1$): vector `candidate`, `objectives`, `recall`, `precision`, `num_features`, `classification_threshold`. |
| `generation_log.jsonl` | Tiến trình mỗi thế hệ trên **tập train**: `archive_size`, `evaluations`, `archive_extrema` (`max_recall`, `max_precision`, `min_num_features`), `best_ideal_distance` ($\min \|\mathbf{F}\|_2$, chỉ dùng chẩn đoán), và `representative` (1 ứng viên duy nhất tối ưu theo `selection_key` trên train). |
| `pareto_archive.jsonl` | Tập nghiệm Pareto cuối trên **train**, sắp theo `(balanced_accuracy, f1)` giảm dần trên train. |
| `validation_archive.jsonl` | Kết quả toàn bộ archive + `constant_0`/`constant_1` trên **validation**, sắp theo `selection_key` giảm dần *(không có ở một số lần chạy phiên 1 cũ trước khi bổ sung log này)*. |
| `evaluation.json` | Báo cáo tổng kết cuối: `fitness_method`, `input_schema`, `selected_model`, `validation_metrics`, `validation_beats_constant_baseline`, `test_metrics`, `test_baselines`, `evaluations`, `elapsed_seconds`. |
| 6 biểu đồ PNG | `convergence_recall.png`, `convergence_precision.png`, `convergence_num_features.png` (theo cùng `representative` mỗi generation), `convergence_ideal_distance.png`, `pareto_final_2d.png` (màu biểu diễn `num_features`), `feature_selection_frequency.png`. |

Công cụ [`summary.py`](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/summary.py) quét toàn bộ thư mục con của `output/`, phân tích hậu tố phiên (`""` $\to$ phiên `1`, `_2` $\to$ `2`, `_3` $\to$ `3`), và xuất các tệp `output/summary/summary.json`, `summary_2.json`, `summary_3.json` tổng hợp `validation_metrics` theo đúng thứ tự `ALGORITHM_ORDER = ("cmdpsofs", "nspsofs", "ibgwo4", "mohho")` và `METHOD_ORDER = ("cooccurrence", "noisy_or", "weighted_mean", "physical_quadratic")`.

---

## 6. Kết Quả Thực Nghiệm Theo Từng Phiên (Phiên 1, Phiên 2, Phiên 3)

Toàn bộ số liệu dưới đây được trích xuất trực tiếp từ **48 tệp `evaluation.json`**, `split.json`, `config.json`, `validation_archive.jsonl` và đối chiếu khớp với `summary.json`, `summary_2.json`, `summary_3.json` trong [TrainingSystem/output](file:///D:/Project/DATN/driver-guardian/ai/OptimalAlgorithsm/TrainingSystem/output).

### 6.1. Tổng quan thông số 3 phiên chạy

Tất cả 48 lần chạy đều dùng chung cấu hình siêu tham số tối ưu: `population_size = 50`, `generations = 100`, `archive_size = 100`, `seed = 42`, `split_seed = 42`, `group_by = "subject"`, chuẩn hóa `feature_encoding = "physical_v1"`, `dimensions = 9` (với `cooccurrence`, `noisy_or`, `weighted_mean`) và `dimensions = 33` (với `physical_quadratic`).

| Phiên | Hậu tố thư mục | Tệp dữ liệu (`data_path`) | SHA-256 (12 ký tự đầu) | Tổng mẫu | Train (nhãn `[0, 1]` / nhóm) | Validation (nhãn `[0, 1]` / nhóm) | Test (nhãn `[0, 1]` / nhóm) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Phiên 1** | *(không hậu tố)* | `drowsiness_physical_30.jsonl` *(bản đầu)* | `490309402509` | **2,281** | 1,369 (`[678, 691]` / 36) | 444 (`[220, 224]` / 12) | 468 (`[240, 228]` / 12) |
| **Phiên 2** | `_2` | `drowsiness_physical_30.jsonl` *(bản cập nhật)* | `df824b1b0479` | **2,144** | 1,296 (`[664, 632]` / 35) | 426 (`[207, 219]` / 11) | 422 (`[214, 208]` / 11) |
| **Phiên 3** | `_3` | `drowsiness_physical_60_visual.jsonl` | `376d87e89586` | **978** | 587 (`[306, 281]` / 35) | 195 (`[96, 99]` / 11) | 196 (`[99, 97]` / 11) |

*(Ghi chú: Cả 3 phiên đều có tỷ lệ nhãn gần cân bằng 50/50 ở mọi tập, và mọi lần chạy trong cả 48 thử nghiệm đều chọn `model = "candidate"` với `validation_beats_constant_baseline = true`.)*

---

### 6.2. Kết quả Phiên 1 (`v1` — `drowsiness_physical_30.jsonl`, 2,281 mẫu)

**Baseline trên Held-out Test** (468 mẫu: 240 alert, 228 drowsy):
- `constant_0`: `balanced_acc = 0.5000`, `F1 = 0.0000`, `recall = 0.0000`, `precision = 0.0000`, `specificity = 1.0000`, `FPR = 0.0000`, `acc = 0.5128`.
- `constant_1`: `balanced_acc = 0.5000`, `F1 = 0.6552`, `recall = 1.0000`, `precision = 0.4872`, `specificity = 0.0000`, `FPR = 1.0000`, `acc = 0.4872`.

| Thuật toán | Hàm Fitness | `nf` | $T_{\text{cls}}$ | Evals | Time (s) | Val B.Acc | Val F1 | Val Rec | Val Prec | Val Spec | Test B.Acc | Test F1 | Test Rec | Test Prec | Test Spec | Test FPR | Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMDPSOFS** | `cooccurrence` | 6 | 0.0767 | 5,000 | 9.63 | 0.7989 | **0.8134** | 0.8661 | 0.7668 | 0.7318 | 0.6729 | 0.7282 | **0.9167** | 0.6040 | 0.4292 | 0.5708 | 0.6667 |
| **CMDPSOFS** | `noisy_or` | 7 | 0.0962 | 5,000 | 9.57 | 0.7879 | 0.7983 | 0.8304 | 0.7686 | 0.7455 | 0.6785 | 0.7263 | 0.8904 | 0.6133 | 0.4667 | 0.5333 | 0.6731 |
| **CMDPSOFS** | `weighted_mean` | 6 | 0.0307 | 5,000 | 9.02 | 0.7968 | 0.8093 | 0.8527 | 0.7702 | 0.7409 | 0.6830 | 0.7318 | 0.9035 | 0.6149 | 0.4625 | 0.5375 | 0.6774 |
| **CMDPSOFS** | `physical_quadratic` | 8 | 0.3180 | 5,000 | 7.75 | 0.7901 | 0.8017 | 0.8393 | 0.7673 | 0.7409 | 0.6813 | 0.7333 | **0.9167** | 0.6111 | 0.4458 | 0.5542 | 0.6752 |
| **NSPSOFS** | `cooccurrence` | 7 | 0.0721 | 5,000 | 10.00 | 0.7950 | 0.7973 | 0.7991 | 0.7956 | 0.7909 | 0.7056 | 0.7436 | 0.8904 | 0.6384 | 0.5208 | 0.4792 | 0.7009 |
| **NSPSOFS** | `noisy_or` | 8 | 0.1241 | 5,000 | 9.21 | 0.7811 | 0.7932 | 0.8304 | 0.7592 | 0.7318 | 0.6838 | 0.7212 | 0.8509 | 0.6258 | 0.5167 | 0.4833 | 0.6795 |
| **NSPSOFS** | `weighted_mean` | 8 | 0.0324 | 5,000 | 8.96 | 0.7782 | 0.8032 | **0.8929** | 0.7299 | 0.6636 | 0.6687 | 0.7257 | **0.9167** | 0.6006 | 0.4208 | 0.5792 | 0.6624 |
| **NSPSOFS** | `physical_quadratic` | 8 | 0.5067 | 5,000 | 7.79 | 0.7685 | 0.7565 | 0.7143 | 0.8040 | 0.8227 | 0.7067 | 0.7362 | 0.8509 | **0.6488** | **0.5625** | **0.4375** | 0.7030 |
| **IBGWO4** | `cooccurrence` | 7 | 0.0593 | 9,950 | 18.05 | 0.7948 | 0.8009 | 0.8170 | 0.7854 | 0.7727 | 0.6976 | 0.7410 | 0.9035 | 0.6280 | 0.4917 | 0.5083 | 0.6923 |
| **IBGWO4** | `noisy_or` | 7 | 0.1454 | 9,950 | 17.84 | 0.7833 | 0.7957 | 0.8348 | 0.7602 | 0.7318 | 0.6879 | 0.7239 | 0.8509 | 0.6299 | 0.5250 | 0.4750 | 0.6838 |
| **IBGWO4** | `weighted_mean` | 6 | 0.0403 | 9,950 | 17.37 | **0.8015** | 0.8103 | 0.8393 | 0.7833 | 0.7636 | 0.6851 | 0.7331 | 0.9035 | 0.6168 | 0.4667 | 0.5333 | 0.6795 |
| **IBGWO4** | `physical_quadratic` | 8 | 0.2767 | 9,950 | 14.32 | 0.7903 | 0.7974 | 0.8170 | 0.7787 | 0.7636 | **0.7144** | **0.7527** | 0.9079 | 0.6429 | 0.5208 | 0.4792 | **0.7094** |
| **MOHHO** | `cooccurrence` | 4 | 0.0838 | 7,074 | 10.92 | 0.7944 | 0.8100 | 0.8661 | 0.7608 | 0.7227 | 0.6660 | 0.7186 | 0.8904 | 0.6024 | 0.4417 | 0.5583 | 0.6603 |
| **MOHHO** | `noisy_or` | 8 | 0.0228 | 7,096 | 12.23 | 0.7861 | 0.7856 | 0.7768 | 0.7945 | 0.7955 | 0.6921 | 0.7266 | 0.8509 | 0.6340 | 0.5333 | 0.4667 | 0.6880 |
| **MOHHO** | `weighted_mean` | 4 | 0.0191 | 7,014 | 11.18 | 0.7927 | 0.7956 | 0.7991 | 0.7920 | 0.7864 | 0.6822 | 0.7250 | 0.8728 | 0.6199 | 0.4917 | 0.5083 | 0.6774 |
| **MOHHO** | `physical_quadratic` | 8 | 0.3304 | 7,109 | 11.85 | 0.7843 | 0.7714 | 0.7232 | **0.8265** | **0.8455** | 0.6943 | 0.7290 | 0.8553 | 0.6352 | 0.5333 | 0.4667 | 0.6902 |

**Điểm nổi bật Phiên 1**:
- **Tốt nhất theo tiêu chí chọn Validation**: `IBGWO4 + weighted_mean` (`Val B.Acc = 0.8015`, `Val F1 = 0.8103`), đạt `Test B.Acc = 0.6851`, `Test F1 = 0.7331`.
- **Tổng quát hóa tốt nhất trên Held-out Test**: `IBGWO4 + physical_quadratic` (`Test B.Acc = 0.7144`, `Test F1 = 0.7527`, `Test Acc = 0.7094`, `TP=207, TN=125, FP=115, FN=21`).
- Có sự sụt giảm khoảng `~0.09–0.12` `balanced_accuracy` từ Validation xuống Test do khoảng cách phân phối giữa 12 subject validation và 12 subject test (FPR trên Test dao động `0.4375–0.5792`).

---

### 6.3. Kết quả Phiên 2 (`_2` — `drowsiness_physical_30.jsonl`, 2,144 mẫu)

**Baselines cố định**:
- **Validation** (426 mẫu: 207 alert, 219 drowsy): `constant_0` (`B.Acc = 0.5000`, `F1 = 0.0000`, `Acc = 0.4859`); `constant_1` (`B.Acc = 0.5000`, `F1 = 0.6791`, `Acc = 0.5141`).
- **Test** (422 mẫu: 214 alert, 208 drowsy): `constant_0` (`B.Acc = 0.5000`, `F1 = 0.0000`, `Acc = 0.5071`); `constant_1` (`B.Acc = 0.5000`, `F1 = 0.6603`, `Acc = 0.4929`).

| Thuật toán | Hàm Fitness | `nf` | $T_{\text{cls}}$ | Evals | Time (s) | Val B.Acc | Val F1 | Val Rec | Val Prec | Val Spec | Test B.Acc | Test F1 | Test Rec | Test Prec | Test Spec | Test FPR | Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMDPSOFS** | `cooccurrence` | 8 | 0.0943 | 5,000 | 25.40 | 0.7575 | 0.7884 | 0.8676 | 0.7224 | 0.6473 | 0.7225 | **0.7542** | **0.8702** | 0.6654 | 0.5748 | 0.4252 | 0.7204 |
| **CMDPSOFS** | `noisy_or` | 8 | 0.1683 | 5,000 | 22.22 | 0.7377 | 0.7592 | 0.7991 | 0.7231 | 0.6763 | 0.7188 | 0.7302 | 0.7740 | 0.6910 | 0.6636 | 0.3364 | 0.7180 |
| **CMDPSOFS** | `weighted_mean` | 8 | 0.0388 | 5,000 | 22.28 | 0.7222 | 0.7761 | 0.9178 | 0.6722 | 0.5266 | 0.6634 | 0.7052 | 0.8221 | 0.6173 | 0.5047 | 0.4953 | 0.6611 |
| **CMDPSOFS** | `physical_quadratic` | 8 | 0.3770 | 5,000 | 18.80 | 0.7493 | 0.7716 | 0.8174 | 0.7306 | 0.6812 | 0.7068 | 0.7156 | 0.7500 | 0.6842 | 0.6636 | 0.3364 | 0.7062 |
| **NSPSOFS** | `cooccurrence` | 8 | 0.0737 | 5,000 | 24.04 | 0.7478 | 0.7627 | 0.7854 | 0.7414 | 0.7101 | **0.7580** | 0.7500 | 0.7356 | **0.7650** | **0.7804** | **0.2196** | **0.7583** |
| **NSPSOFS** | `noisy_or` | 8 | 0.1320 | 5,000 | 9.65 | 0.7252 | 0.7542 | 0.8128 | 0.7036 | 0.6377 | 0.7097 | 0.7285 | 0.7933 | 0.6735 | 0.6262 | 0.3738 | 0.7085 |
| **NSPSOFS** | `weighted_mean` | 7 | 0.0442 | 5,000 | 7.79 | 0.7178 | 0.7285 | 0.7352 | 0.7220 | 0.7005 | 0.7042 | 0.7100 | 0.7356 | 0.6861 | 0.6729 | 0.3271 | 0.7038 |
| **NSPSOFS** | `physical_quadratic` | 8 | 0.4974 | 5,000 | 6.23 | 0.7597 | 0.7723 | 0.7900 | 0.7555 | 0.7295 | 0.7184 | 0.7226 | 0.7452 | 0.7014 | 0.6916 | 0.3084 | 0.7180 |
| **IBGWO4** | `cooccurrence` | 8 | 0.0905 | 9,950 | 45.75 | **0.7600** | **0.8054** | 0.9452 | 0.7017 | 0.5749 | 0.6521 | 0.7052 | 0.8510 | 0.6020 | 0.4533 | 0.5467 | 0.6493 |
| **IBGWO4** | `noisy_or` | 7 | 0.1296 | 9,950 | 43.04 | 0.7261 | 0.7677 | 0.8676 | 0.6884 | 0.5845 | 0.7072 | 0.7244 | 0.7837 | 0.6736 | 0.6308 | 0.3692 | 0.7062 |
| **IBGWO4** | `weighted_mean` | 6 | 0.0843 | 9,950 | 41.84 | 0.7495 | 0.7482 | 0.7260 | **0.7718** | **0.7729** | 0.7253 | 0.7251 | 0.7356 | 0.7150 | 0.7150 | 0.2850 | 0.7251 |
| **IBGWO4** | `physical_quadratic` | 8 | 0.3434 | 9,950 | 31.92 | 0.7561 | 0.7593 | 0.7489 | 0.7700 | 0.7633 | 0.7183 | 0.7213 | 0.7404 | 0.7032 | 0.6963 | 0.3037 | 0.7180 |
| **MOHHO** | `cooccurrence` | 8 | 0.0589 | 7,046 | 32.64 | 0.7233 | 0.7858 | **0.9635** | 0.6635 | 0.4831 | 0.6549 | 0.7135 | 0.8798 | 0.6000 | 0.4299 | 0.5701 | 0.6517 |
| **MOHHO** | `noisy_or` | 8 | 0.1235 | 7,058 | 28.47 | 0.7314 | 0.7670 | 0.8493 | 0.6992 | 0.6135 | 0.7191 | 0.7350 | 0.7933 | 0.6846 | 0.6449 | 0.3551 | 0.7180 |
| **MOHHO** | `weighted_mean` | 8 | 0.0417 | 7,064 | 27.45 | 0.7240 | 0.7633 | 0.8539 | 0.6900 | 0.5942 | 0.7074 | 0.7281 | 0.7981 | 0.6694 | 0.6168 | 0.3832 | 0.7062 |
| **MOHHO** | `physical_quadratic` | 8 | 0.1180 | 7,088 | 25.35 | 0.7412 | 0.7523 | 0.7626 | 0.7422 | 0.7198 | 0.7087 | 0.7092 | 0.7212 | 0.6977 | 0.6963 | 0.3037 | 0.7085 |

**Điểm nổi bật Phiên 2**:
- **Tốt nhất theo tiêu chí chọn Validation**: `IBGWO4 + cooccurrence` (`Val B.Acc = 0.7600`, `Val F1 = 0.8054`), tuy nhiên điểm chọn này có độ nhạy rất cao nhưng độ đặc hiệu thấp (`Val Spec = 0.5749`), dẫn tới quá khớp ngưỡng trên Test (`Test B.Acc = 0.6521`, `Test FPR = 0.5467`).
- **Tổng quát hóa tốt nhất trên Held-out Test**: `NSPSOFS + cooccurrence` đạt **`Test B.Acc = 0.7580`**, `Test Acc = 0.7583`, `Test Spec = 0.7804`, `Test FPR = 0.2196` (`TP=153, TN=167, FP=47, FN=55`), thậm chí nhỉnh hơn cả kết quả Validation của chính nó (`0.7478`).
- Khoảng cách giữa Validation và Test thu hẹp rõ rệt so với Phiên 1 (trung bình chỉ lệch `~0.015–0.047`).

---

### 6.4. Kết quả Phiên 3 (`_3` — `drowsiness_physical_60_visual.jsonl`, 978 mẫu)

**Baselines cố định**:
- **Validation** (195 mẫu: 96 alert, 99 drowsy): `constant_0` (`B.Acc = 0.5000`, `F1 = 0.0000`, `Acc = 0.4923`); `constant_1` (`B.Acc = 0.5000`, `F1 = 0.6735`, `Acc = 0.5077`).
- **Test** (196 mẫu: 99 alert, 97 drowsy): `constant_0` (`B.Acc = 0.5000`, `F1 = 0.0000`, `Acc = 0.5051`); `constant_1` (`B.Acc = 0.5000`, `F1 = 0.6621`, `Acc = 0.4949`).

| Thuật toán | Hàm Fitness | `nf` | $T_{\text{cls}}$ | Evals | Time (s) | Val B.Acc | Val F1 | Val Rec | Val Prec | Val Spec | Test B.Acc | Test F1 | Test Rec | Test Prec | Test Spec | Test FPR | Test Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMDPSOFS** | `cooccurrence` | 8 | 0.1014 | 5,000 | 28.69 | 0.7732 | 0.7925 | 0.8485 | 0.7434 | 0.6979 | **0.7413** | **0.7713** | **0.8866** | 0.6825 | 0.5960 | 0.4040 | **0.7398** |
| **CMDPSOFS** | `noisy_or` | 7 | 0.1115 | 5,000 | 27.45 | 0.7195 | 0.7769 | 0.9495 | 0.6573 | 0.4896 | 0.6803 | 0.7225 | 0.8454 | 0.6308 | 0.5152 | 0.4848 | 0.6786 |
| **CMDPSOFS** | `weighted_mean` | 8 | 0.0354 | 5,000 | 25.77 | 0.7263 | 0.7602 | 0.8485 | 0.6885 | 0.6042 | 0.7357 | 0.7570 | 0.8351 | 0.6923 | 0.6364 | 0.3636 | 0.7347 |
| **CMDPSOFS** | `physical_quadratic` | 8 | 0.4927 | 5,000 | 19.41 | 0.7345 | 0.7143 | 0.6566 | **0.7831** | **0.8125** | 0.6780 | 0.6557 | 0.6186 | 0.6977 | 0.7374 | 0.2626 | 0.6786 |
| **NSPSOFS** | `cooccurrence` | 8 | 0.0955 | 5,000 | 12.86 | **0.7838** | 0.7981 | 0.8384 | 0.7615 | 0.7292 | 0.7312 | 0.7644 | **0.8866** | 0.6719 | 0.5758 | 0.4242 | 0.7296 |
| **NSPSOFS** | `noisy_or` | 8 | 0.1035 | 5,000 | 20.96 | 0.7224 | 0.7379 | 0.7677 | 0.7103 | 0.6771 | 0.7198 | 0.7291 | 0.7629 | 0.6981 | 0.6768 | 0.3232 | 0.7194 |
| **NSPSOFS** | `weighted_mean` | 8 | 0.0704 | 5,000 | 6.40 | 0.7445 | 0.7312 | 0.6869 | 0.7816 | 0.8021 | 0.7243 | 0.7158 | 0.7010 | 0.7312 | 0.7475 | 0.2525 | 0.7245 |
| **NSPSOFS** | `physical_quadratic` | 8 | 0.3531 | 5,000 | 24.53 | 0.7255 | 0.7706 | 0.8990 | 0.6742 | 0.5521 | 0.7157 | 0.7477 | 0.8557 | 0.6640 | 0.5758 | 0.4242 | 0.7143 |
| **IBGWO4** | `cooccurrence` | 8 | 0.0958 | 9,950 | 49.23 | 0.7716 | **0.8103** | 0.9495 | 0.7068 | 0.5938 | 0.6908 | 0.7382 | **0.8866** | 0.6324 | 0.4949 | 0.5051 | 0.6888 |
| **IBGWO4** | `noisy_or` | 7 | 0.1713 | 9,950 | 49.63 | 0.7295 | 0.7072 | 0.6465 | 0.7805 | **0.8125** | 0.7393 | 0.7243 | 0.6907 | **0.7614** | **0.7879** | **0.2121** | **0.7398** |
| **IBGWO4** | `weighted_mean` | 8 | 0.0447 | 9,950 | 52.09 | 0.7307 | 0.7739 | 0.8990 | 0.6794 | 0.5625 | 0.7207 | 0.7489 | 0.8454 | 0.6721 | 0.5960 | 0.4040 | 0.7194 |
| **IBGWO4** | `physical_quadratic` | 7 | 0.3157 | 9,950 | 70.50 | 0.7330 | 0.7426 | 0.7576 | 0.7282 | 0.7083 | 0.7402 | 0.7488 | 0.7835 | 0.7170 | 0.6970 | 0.3030 | **0.7398** |
| **MOHHO** | `cooccurrence` | 8 | 0.0694 | 7,077 | 8.41 | 0.7038 | 0.7692 | **0.9596** | 0.6419 | 0.4479 | 0.6453 | 0.7107 | **0.8866** | 0.5931 | 0.4040 | 0.5960 | 0.6429 |
| **MOHHO** | `noisy_or` | 8 | 0.0024 | 7,086 | 24.62 | 0.7161 | 0.7511 | 0.8384 | 0.6803 | 0.5938 | 0.7255 | 0.7477 | 0.8247 | 0.6838 | 0.6263 | 0.3737 | 0.7245 |
| **MOHHO** | `weighted_mean` | 4 | 0.0850 | 7,077 | 13.74 | 0.7199 | 0.7731 | 0.9293 | 0.6619 | 0.5104 | 0.6952 | 0.7273 | 0.8247 | 0.6504 | 0.5657 | 0.4343 | 0.6939 |
| **MOHHO** | `physical_quadratic` | 8 | 0.1739 | 7,101 | 35.59 | 0.7543 | 0.7500 | 0.7273 | 0.7742 | 0.7812 | 0.7296 | 0.7282 | 0.7320 | 0.7245 | 0.7273 | 0.2727 | 0.7296 |

**Điểm nổi bật Phiên 3**:
- **Tốt nhất theo tiêu chí chọn Validation**: `NSPSOFS + cooccurrence` (`Val B.Acc = 0.7838`, `Val F1 = 0.7981`), đạt `Test B.Acc = 0.7312`, `Test F1 = 0.7644` (`TP=86, TN=57, FP=42, FN=11`).
- **Tổng quát hóa tốt nhất trên Held-out Test**: `CMDPSOFS + cooccurrence` (`Test B.Acc = 0.7413`, `Test F1 = 0.7713`, `Test Acc = 0.7398`, `TP=86, TN=59, FP=40, FN=11`), theo sát bởi `IBGWO4 + physical_quadratic` (`0.7402`) và `IBGWO4 + noisy_or` (`0.7393`, có FPR thấp nhất phiên là `0.2121`).

---

### 6.5. Tổng hợp xếp hạng & so sánh xuyên phiên

#### Bảng mô hình đạt hạng nhất mỗi phiên (theo quy tắc chọn Validation vs. Held-out Test)

| Phiên | Hạng nhất theo **Validation** (`selection_key`) | Val B.Acc / F1 | Test B.Acc / F1 tương ứng | Hạng nhất trên **Held-out Test** | Test B.Acc / F1 | Val B.Acc / F1 tương ứng |
| :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **Phiên 1** | `IBGWO4 + weighted_mean` | `0.8015` / `0.8103` | `0.6851` / `0.7331` | `IBGWO4 + physical_quadratic` | `0.7144` / `0.7527` | `0.7903` / `0.7974` |
| **Phiên 2** | `IBGWO4 + cooccurrence` | `0.7600` / `0.8054` | `0.6521` / `0.7052` | `NSPSOFS + cooccurrence` | **`0.7580`** / `0.7500` | `0.7478` / `0.7627` |
| **Phiên 3** | `NSPSOFS + cooccurrence` | `0.7838` / `0.7981` | `0.7312` / `0.7644` | `CMDPSOFS + cooccurrence` | `0.7413` / **`0.7713`** | `0.7732` / `0.7925` |

#### Trung bình `balanced_accuracy` và thời gian thực thi theo Thuật toán & Hàm Fitness (mỗi giá trị là trung bình cộng 4 tổ hợp)

| Nhóm phân tích | Phiên 1: Mean Val B.Acc | Phiên 1: Mean Test B.Acc | Phiên 1: Time TB | Phiên 2: Mean Val B.Acc | Phiên 2: Mean Test B.Acc | Phiên 2: Time TB | Phiên 3: Mean Val B.Acc | Phiên 3: Mean Test B.Acc | Phiên 3: Time TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Theo Thuật toán** | | | | | | | | | |
| `CMDPSOFS` (5,000 evals) | **0.7934** | 0.6789 | **8.99s** | 0.7417 | 0.7029 | 22.18s | 0.7384 | 0.7088 | 25.33s |
| `NSPSOFS` (5,000 evals) | 0.7807 | 0.6912 | **8.99s** | 0.7376 | **0.7226** | **11.92s** | **0.7440** | **0.7227** | **16.19s** |
| `IBGWO4` (9,950 evals) | 0.7925 | **0.6962** | 16.89s | **0.7479** | 0.7007 | 40.64s | 0.7412 | **0.7227** | 55.36s |
| `MOHHO` (~7,070 evals) | 0.7894 | 0.6837 | 11.54s | 0.7300 | 0.6975 | 28.48s | 0.7235 | 0.6989 | 20.59s |
| **Theo Hàm Fitness** | | | | | | | | | |
| `cooccurrence` | **0.7958** | 0.6855 | — | 0.7471 | 0.6969 | — | **0.7581** | 0.7021 | — |
| `noisy_or` | 0.7846 | 0.6856 | — | 0.7301 | **0.7137** | — | 0.7219 | 0.7162 | — |
| `weighted_mean` | 0.7923 | 0.6798 | — | 0.7284 | 0.7001 | — | 0.7304 | **0.7190** | — |
| `physical_quadratic` | 0.7833 | **0.6992** | — | **0.7516** | 0.7130 | — | 0.7368 | 0.7159 | — |

#### Tổng kết nhận xét kỹ thuật từ 3 phiên thực nghiệm

1. **Hiệu quả tổng quát hóa & chi phí tính toán**: `NSPSOFS` đạt trung bình `Test Balanced Accuracy` cao nhất hoặc đồng hạng cao nhất ở cả Phiên 2 (`0.7226`) và Phiên 3 (`0.7227`), chỉ với `5,000` lượt đánh giá (bằng một nửa `IBGWO4`) và thời gian chạy nhanh nhất ở Phiên 2 (`11.92s`) lẫn Phiên 3 (`16.19s`).
2. **Độ ổn định giữa Validation và Test**: Các hàm `cooccurrence` và `weighted_mean` thường đạt đỉnh rất cao trên Validation nhưng dễ chọn nhầm ứng viên lệch về Recall cao / Specificity thấp (như `IBGWO4 + cooccurrence` ở Phiên 2 hoặc `MOHHO + cooccurrence` ở Phiên 3). Ngược lại, `physical_quadratic` và `noisy_or` giữ cân bằng Recall–Specificity ổn định hơn trên Test (đạt trung bình Test B.Acc cao nhất ở Phiên 1 và Phiên 2).
3. **Số lượng đặc trưng hoạt động (`num_features`)**: Do toàn bộ trọng số là liên tục trong $[0, 1]$ và hàm mục tiêu không phạt số đặc trưng, đa số các nghiệm được chọn sử dụng từ **6 đến 8 đặc trưng** (`nf = 7` hoặc `8` chiếm 41/48 lần chạy; `nf = 6` chiếm 4/48 lần chạy); chỉ `MOHHO` ở Phiên 1 (`cooccurrence`, `weighted_mean`) và Phiên 3 (`weighted_mean`) hội tụ về nghiệm thưa với `nf = 4` (3/48 lần chạy).
