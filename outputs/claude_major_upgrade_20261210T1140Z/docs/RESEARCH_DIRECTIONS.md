# Bảng so sánh ba họ giải pháp (có nguồn)

Checkpoint, revision và license dưới đây được đọc trực tiếp từ Hugging Face Hub API trên Vast
ngày 10/12/2026 (`HfApi().model_info`). AP công bố trên COCO/LVIS **không** được dùng làm AP dự kiến
cho bộ dữ liệu công trường; chỉ số trên dataset này đều do pilot đo.

## 1. Detector open-vocabulary mạnh hơn (zero-shot)

| Ứng viên | Nguồn | Revision (HF) | License | Trọng số | Nhập prompt / trả box | Ghi chú |
|---|---|---|---|---|---|---|
| Grounding DINO tiny (đang dùng) | Liu et al., [arXiv:2303.05499](https://arxiv.org/abs/2303.05499); [model card](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | a2bb814 | Apache-2.0 | 0,7 GB | Chuỗi cụm từ cách nhau ". "; logits theo token, box cxcywh chuẩn hoá | Mốc so sánh |
| Grounding DINO base | [model card](https://huggingface.co/IDEA-Research/grounding-dino-base) | 12bdfa3 | Apache-2.0 | 0,93 GB | Như trên, cùng processor | Không cần đổi dependency |
| MM-Grounding-DINO base/large (`_all`) | Zhao et al., [arXiv:2401.02361](https://arxiv.org/abs/2401.02361); [Transformers docs](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino) | b32293f / 0445d0a | Apache-2.0 | 0,94 / 1,38 GB | Cùng API `AutoModelForZeroShotObjectDetection` (có trong Transformers 4.57.6 đang cài) | Dữ liệu huấn luyện gồm O365, GoldG, V3Det…; chưa kiểm được có trùng ảnh CSS/Construction-PPE/Pictor hay không |
| LLMDet base/large | Fu et al., CVPR 2025, [arXiv:2501.18954](https://arxiv.org/abs/2501.18954); [code Apache-2.0](https://github.com/iSEE-Laboratory/LLMDet) | 3537869 / bec37f2 | Apache-2.0 | 0,94 / 1,38 GB | Cùng kiến trúc MM-GDINO trong Transformers | |
| OWLv2 base/large | Minderer et al., [arXiv:2306.09683](https://arxiv.org/abs/2306.09683); [model card](https://huggingface.co/google/owlv2-base-patch16-ensemble) | cfd3195 / 95e2693 | Apache-2.0 | 0,62 / 1,75 GB | Một truy vấn văn bản mỗi lớp, ảnh pad vuông 960 | Họ detector khác (CLIP-based); để sau vì cần adapter khác |
| YOLO-World lớn hơn (l/x) | Cheng et al., [arXiv:2401.17270](https://arxiv.org/abs/2401.17270); [Ultralytics docs](https://docs.ultralytics.com/models/yolo-world/) | — | AGPL-3.0 ([Ultralytics licensing](https://www.ultralytics.com/license)) | — | `set_classes` | Audit cho thấy YOLO-World yếu nhất ở lớp PPE nhỏ và lớp phủ định; không ưu tiên |

Giả thuyết: backbone lớn hơn và dữ liệu grounding rộng hơn tăng recall vật nhỏ (hardhat, gloves,
boots) và giảm nhầm lớp. Rủi ro: chậm hơn; điểm số không hiệu chỉnh giống bản tiny nên ngưỡng
hiển thị phải chọn lại; prompt phủ định vẫn không được hiểu (xem họ 2). Điều kiện chứng minh:
AP50:95 val cao hơn mốc **cùng chế độ prompt**, cùng evaluator; lớp nào giảm phải nêu; sau khi
khoá cấu hình cần một tập ảnh độc lập đã duyệt nhãn.

## 2. Pipeline theo từng người

| Thành phần | Nguồn | Vai trò |
|---|---|---|
| Lý do bỏ prompt phủ định | Alhamoud et al., CVPR 2025, [arXiv:2501.09425](https://arxiv.org/abs/2501.09425) (VLM thường ở mức đoán ngẫu nhiên với phủ định) | Giải thích vì sao "head without a safety helmet" bắn vào đầu có mũ (audit: 92 box) |
| Vùng đầu/thân từ hình học box người | Học trung vị trên **train** (8.075 đầu, 8.655 thân) | Không cần model mới, chạy tức thì |
| Vùng cơ thể từ keypoint (đề xuất bước sau) | ViTPose, Xu et al., [arXiv:2204.12484](https://arxiv.org/abs/2204.12484); [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple), Apache-2.0 | Sửa lỗi tư thế cúi/ngồi mà hình học cố định không bắt được (thấy trong case sheet) |
| Gán PPE cho đúng người | Gán mỗi box PPE cho vùng của một người có tỷ lệ phủ lớn nhất | Tránh mượn áo của người bên cạnh |
| Ba trạng thái | has_ppe / missing / insufficient_evidence | Model bỏ sót PPE không tự thành "thiếu" nếu người quá nhỏ, bị che, hoặc điểm PPE lưng chừng |
| Đánh giá kiểu federated | LVIS, Gupta et al., [arXiv:1908.03195](https://arxiv.org/abs/1908.03195) | Cơ sở cho AP theo phạm vi nhãn nguồn (báo cạnh AP chuẩn) |
| Phân loại lỗi | TIDE, Bolya et al., [arXiv:2008.08115](https://arxiv.org/abs/2008.08115) | Cách chia lỗi: bỏ sót, lệch box, nhầm lớp, điểm thấp |

Xử lý người nhỏ: chiều cao box < h_min ⇒ chưa đủ bằng chứng; có thể bổ sung suy luận theo ô
(SAHI, Akyon et al., [arXiv:2202.06934](https://arxiv.org/abs/2202.06934)) cho ảnh có người nhỏ.
Người chồng nhau: vùng bị box người đứng trước (đáy box thấp hơn) che ≥ 50% ⇒ chưa đủ bằng chứng.

## 3. Huấn luyện có giám sát cho PPE (đề xuất, chưa chạy)

| Phương án | Nguồn | Ưu | Nhược / rủi ro |
|---|---|---|---|
| Fine-tune detector đóng (RF-DETR S/M) | Robinson et al., [arXiv:2511.09554](https://arxiv.org/abs/2511.09554); [license page](https://roboflow.com/model-licenses/rf-detr) (N–L Apache-2.0) | Học trực tiếp hình dạng PPE công trường; nhanh lúc chạy | Cần nhãn đầy đủ trên mọi ảnh train; nhãn thiếu theo nguồn thành "nền" ⇒ học sai |
| Fine-tune YOLO11 | [Ultralytics](https://docs.ultralytics.com/) | Công cụ có sẵn trong venv | AGPL-3.0 cho model sinh ra |
| Fine-tune Grounding DINO / MM-GDINO | [MM-GDINO paper](https://arxiv.org/abs/2401.02361) | Giữ open-vocab | VRAM và thời gian lớn hơn nhiều |
| Bộ phân loại vùng cơ thể (crop đầu/thân → có/không/không rõ) | Ví dụ backbone ViT/ConvNeXt nhỏ | Cần nhãn ít hơn (1 nhãn/vùng), khớp trực tiếp với trạng thái theo người | Phụ thuộc chất lượng box người và vùng |

Ước lượng nhãn: train hiện có 3.865 ảnh, 50.991 box nguồn (chưa duyệt). Pictor (500 ảnh train)
chỉ có person/hardhat/vest; CSS không có gloves/boots/goggles; Construction-PPE không có mask/cone/vehicle.
Fine-tune detector cần mặt nạ "lớp có gán nhãn" theo nguồn trong loss, hoặc chỉ dùng các nguồn
có đủ lớp. Bộ phân loại vùng: crop từ box người GT train có nhãn vest/no_vest (CSS + Construction-PPE
≈ 6.000 thân có trạng thái) và hardhat/no_hardhat (≈ 7.000 đầu) đủ cho pilot; cần thêm lớp
"không xác định" do người gán (≥ 300–500 mẫu) mới học được trạng thái thứ ba.
Chống rò rỉ: dùng group_id hiện có (SHA-256, tên gốc CSS trước `.rf.`, dHash) — chỉ huấn luyện
trên train, chọn epoch/ngưỡng trên val, không chạy test cho tới khi khoá cấu hình.
Kết quả huấn luyện và kết quả zero-shot phải là hai thí nghiệm riêng.
