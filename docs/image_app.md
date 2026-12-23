# Phân tích một ảnh công trường

Trong container Vast, từ thư mục project:

    .venv-runtime/bin/python -m src.image_app --device cuda:0 --port 17070

Giữ cửa sổ trên mở. Mở cửa sổ PowerShell thứ hai trên Windows, chạy:

    ssh -o ExitOnForwardFailure=yes -N -L 17070:127.0.0.1:17070 -p <SSH_PORT> root@<SERVER_IP>

Mở http://127.0.0.1:17070 trong trình duyệt. Nếu cổng 17070 trên
Windows đã có ứng dụng dùng, đổi số cổng đầu tiên của tham số -L và
mở trình duyệt theo cổng mới. Ứng dụng lắng nghe trên loopback của
container và được thiết kế để demo riêng qua SSH.

Chọn một tệp JPG hoặc PNG tĩnh, tối đa 12 MiB và 16 megapixel. Máy chủ
xử lý ảnh trong bộ nhớ. Lượt đầu của mỗi profile gồm thời gian nạp model.
Model được dùng lại trong cùng tiến trình. Việc mở trang chưa tải model.
Tắt SAM 2 để chạy nhanh, hoặc bật để xem mask và tải RLE trong JSON.
Mỗi lượt SAM 2 xử lý tối đa 24 box đủ điều kiện có điểm cao nhất.
Phần phát hiện vẫn giữ nguyên số box đạt ngưỡng hiển thị.

- YOLO tự chọn chạy thêm độ phân giải cao khi không thấy người đủ điểm
  hoặc có box người nhỏ. Ngưỡng hiển thị 0,25.
- YOLO hai độ phân giải luôn chạy cả 640 và 960. Ngưỡng hiển thị 0,25.
- Grounding DINO dùng prompt v3 và ngưỡng box 0,35.

JSON dùng XYXY pixel của ảnh sau khi áp dụng hướng EXIF, lưu thời gian
từng bước và ID nối box với mask. Box no_* là ứng viên cần người xem xác
nhận. Kết quả rỗng chỉ nghĩa là chưa có box đạt ngưỡng.

Máy chủ báo thời gian giải mã ảnh, chuẩn bị model, detector, SAM 2 và vẽ.
Trình duyệt báo thời gian tải ảnh đến khi nhận JSON. AP vẫn đo bằng
quy trình có GT riêng. Xem [Python http.server](https://docs.python.org/3/library/http.server.html)
về phạm vi sử dụng của web server; chế độ này dành cho demo riêng qua SSH.
