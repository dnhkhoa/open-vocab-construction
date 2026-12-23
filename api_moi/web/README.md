# Giao diện An toàn công trường

Bấm đúp `index.html` là chạy, không cần cài đặt. Khi chưa có API, "Xem ảnh mẫu" dùng hình minh họa và kết quả dựng tay, **không phải đầu ra của mô hình**.

## Nối API

Mở mục trạng thái ở góc phải trên và nhập địa chỉ, hoặc điền `API_BASE` trong `config.js`. Nếu JSON của server có dạng khác, chỉ cần sửa hàm `adapt()` trong `api.js`.

Đây là dạng API do giao diện đề xuất. App cũ chưa được đối chiếu với dạng này.

`GET /health` trả mã 200 và JSON bất kỳ, ví dụ `{"status":"ok"}`.

`POST /analyze` nhận `multipart/form-data`:

| Trường | Nội dung |
|---|---|
| `image` | file JPG, PNG hoặc WebP |
| `profile` | `llmdet_ft_person` (Kỹ) hoặc `yolo_adaptive` (Nhanh) |
| `prompts` | chuỗi JSON, các vật thể cần tìm thêm, ví dụ `["máy xúc"]`. Mô hình đọc prompt tiếng Anh nên server cần dịch, hoặc người dùng gõ tiếng Anh |
| `masks` | `true` hoặc `false` |

Trả về:

```json
{
  "image": {"width": 1600, "height": 900},
  "persons": [
    {"id": "p1", "box": [100, 80, 220, 460], "score": 0.92,
     "hardhat": "missing", "vest": "ok", "priority": true, "reason": "Không thấy mũ ở vùng đầu"}
  ],
  "detections": [
    {"id": "d1", "label": "person", "score": 0.92, "box": [100, 80, 220, 460],
     "person_id": "p1", "mask": [[100, 80], [220, 80], [220, 460]]}
  ],
  "model": "llmdet_base_ft", "timing_ms": 161
}
```

- `hardhat` và `vest` nhận `ok`, `missing` hoặc `unknown`.
- `box` là `[x1, y1, x2, y2]` theo pixel.
- `mask` là đa giác, danh sách đa giác, hoặc `null`. Chưa đọc được RLE.
- Khóa truy cập, nếu có, được gửi ở header `Authorization: Bearer ...` và chỉ giữ trong tab đang mở.

## Server cần có

- **CORS**: cho phép origin của giao diện. Mở bằng cách bấm đúp thì origin là `null`.
- **EXIF**: xoay ảnh theo EXIF trước khi chạy (`ImageOps.exif_transpose`), nếu không khung sẽ lệch.
- **HTTPS**: nếu đưa giao diện lên một trang HTTPS thì API cũng phải là HTTPS. Chạy trên máy cá nhân thì dùng SSH tunnel tới `http://127.0.0.1:<cổng>`.
