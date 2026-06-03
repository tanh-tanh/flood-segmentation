# webapp — Flood Segmentation (UNet v7b)

Flask web demo dùng UNet với encoder ResNet34 (pretrained ImageNet) — kết quả tốt
nhất trong loạt thử nghiệm v1–v7b.

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> CPU-only: `pip install` mặc định cài torch bản CPU.
> Cài GPU: theo hướng dẫn ở <https://pytorch.org>.

## Lấy weights

`custom_unet_resnet34_v7b.pth` (~106 MB) **không nằm trong git** — tải từ
[GitHub Releases](../../releases) của repo, đặt vào `models/`:

```
webapp/models/
├── custom_unet_resnet34_v7b.pth     # ← tải về
└── training_history_v7b.json        # đã có sẵn
```

Hoặc tự huấn luyện lại bằng [`../notebooks/v7b_custom_backbone.ipynb`](../notebooks/v7b_custom_backbone.ipynb).

## Chạy

```powershell
python app.py
```

Mở <http://localhost:5000>. Đổi cổng: `$env:PORT=8000; python app.py`.

## API

| Endpoint        | Method | Mô tả                                                |
|----------------|-------|------------------------------------------------------|
| `/`            | GET   | UI                                                   |
| `/api/predict` | POST  | multipart `image` → JSON `{original, mask, overlay, stats}` (base64 PNG) |
| `/api/history` | GET   | trả `training_history_v7b.json` cho Chart.js         |

## Kiến trúc model

- Encoder: ResNet34 (ImageNet) — 5 stages (1/2 → 1/32 spatial)
- Decoder: 4 ConvTranspose + ConvBlock với skip connection
- Input: RGB 256×256, normalize bằng ImageNet mean/std
- Output: 2 lớp (background, flood) — argmax/softmax cho mask

Chi tiết: [`model.py`](model.py).
