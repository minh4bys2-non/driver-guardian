# Driver Guardian — Docker Quickstart (Zero-Config Onboarding)

Hướng dẫn này giúp thành viên mới trong dự án khởi chạy toàn bộ **Oracle Database (`FREEPDB1`)** và **FastAPI Backend** chỉ bằng **1 lệnh**, không cần cài thủ công Oracle, Python, virtual environment hay tự chạy script SQL.

## 1. Yêu cầu duy nhất

- Đã cài **Docker Desktop** (Windows/macOS) hoặc **Docker Engine / Podman** (Linux).

## 2. Khởi chạy toàn bộ Backend + Oracle (1 lệnh)

Tại thư mục gốc của repository:

```bash
docker compose up -d --build
```

Docker sẽ tự động:
1. Kéo image `gvenzl/oracle-free:23-slim-faststart` và tạo user `driver_guardian` trong `FREEPDB1`.
2. Tự chạy đầy đủ 4 file schema/migration (`001`..`003` + `client_event_id`) và dữ liệu mẫu (`LOAD_DEMO_SEED=true`).
3. Build image FastAPI (`python:3.12-slim` + `oracledb` thin mode, không cần Oracle Instant Client).
4. Chờ Oracle `healthy` rồi mở API tại `http://localhost:8000`.

## 3. Kiểm tra hệ thống đã sẵn sàng

```bash
docker compose ps
```

Mở trình duyệt hoặc gọi:
- `http://localhost:8000/health` → `200 OK`
- `http://localhost:8000/health/database` → `200 OK`
- `http://localhost:8000/docs` → Swagger UI

## 4. Kết nối với ứng dụng Android (USB)

Sau khi cắm điện thoại Android thật qua USB:

```bash
adb reverse tcp:8001 tcp:8000
```

*(Trên Samsung Galaxy A05s, cổng `8000` bị dịch vụ hệ thống chiếm nên app Debug mặc định kết nối qua `localhost:8001` → forward tới Backend `8000`.)*

## 5. Tùy chỉnh cấu hình (không bắt buộc)

Mặc định dự án chạy luôn mà **không cần tạo file `.env`**. Nếu cần đổi cổng, mật khẩu hoặc bật kiểm tra `GOOGLE_CLIENT_ID`:

1. Sao chép `.env.docker.example` thành `.env` tại thư mục gốc repo.
2. Chỉnh giá trị cần thiết rồi chạy lại:
   ```bash
   docker compose up -d --build
   ```

## 6. Dừng & dọn dẹp

- **Dừng container (giữ nguyên dữ liệu Oracle):**
  ```bash
  docker compose down
  ```
- **Reset sạch database để chạy lại init SQL từ đầu:**
  ```bash
  docker compose down -v
  docker compose up -d --build
  ```

> **Lưu ý bảo mật:** Mật khẩu mặc định và `JWT_SECRET_KEY` trong `docker-compose.yml` chỉ dành cho môi trường **dev/demo cục bộ**. Khi triển khai staging/production, bắt buộc đặt mật khẩu mạnh, `JWT_SECRET_KEY` ngẫu nhiên và bọc **HTTPS** qua reverse proxy (Caddy/Nginx).
