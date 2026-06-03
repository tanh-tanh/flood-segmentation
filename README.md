# Thành viên và nhiệm vụ
Hoàng Đinh Tuấn Anh - triển khai và thử nghiệm 7 notebook và đánh giả kết quả
Claude - Build app lên và viết docs
# Flood Segmentation

Phát hiện và phân vùng (segmentation) vùng ngập lũ trên ảnh hàng không / vệ tinh,
gồm hai cách tiếp cận:

| Hướng tiếp cận | Thư mục | Mô tả |
|----------------|---------|------|
| Deep Learning  | [`webapp/`](webapp/)       | Flask + UNet (ResNet34 encoder) — kết quả tốt nhất (v7b) |
| Classical CV   | [`classical/`](classical/) | Flask + OpenCV (color/threshold) — phiên bản cơ sở để so sánh |

Notebook huấn luyện (v1 → v7b) nằm trong [`notebooks/`](notebooks/) — xem
[`notebooks/README.md`](notebooks/README.md) để biết sự khác nhau giữa các phiên bản.

---

## Cấu trúc repo

```
flood-segmentation/
├── webapp/              # Flask app + UNet v7 (DL)
│   ├── app.py
│   ├── model.py         # UNetPretrained (ResNet34 encoder + custom decoder)
│   ├── predictor.py     # load weights + inference
│   ├── static/          # JS / CSS
│   ├── templates/       # index.html
│   ├── models/          # .pth weights (gitignored — tải từ Release)
│   └── requirements.txt
├── classical/           # Flask app + OpenCV (baseline)
│   ├── app.py
│   ├── flood_detector.py
│   ├── templates/
│   └── requirements.txt
├── notebooks/           # 7 notebook training v1–v7
├── scripts/             # script helper (export notebook v1)
├── docs/
│   └── ARCHITECTURE.md  # mô tả tiến hoá model qua các phiên bản
├── .gitignore
├── LICENSE
└── README.md
```

---

## Chạy nhanh — Web app (UNet v7)

```powershell
cd webapp
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Tải file weight `custom_unet_resnet34_v7b.pth` từ **GitHub Releases** của repo này
và đặt vào `webapp/models/`. Sau đó:

```powershell
python app.py
```

Mở <http://localhost:5000>, upload ảnh, bấm **Dự đoán**.

> Chưa có weight? Mở [`notebooks/v7b_custom_backbone.ipynb`](notebooks/v7b_custom_backbone.ipynb)
> trên Kaggle/Colab để huấn luyện và xuất ra `.pth`.

---

## Chạy nhanh — Classical (OpenCV)

```powershell
cd classical
pip install -r requirements.txt
python app.py
```

Phiên bản này không cần model weight — chỉ ngưỡng màu/HSV, dùng làm baseline để
so sánh với phiên bản DL.

---

## Notebooks

Tóm tắt phiên bản (xem [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) để biết chi tiết):

| Notebook                        | Thay đổi chính so với bản trước                |
|--------------------------------|-----------------------------------------------|
| `v1_baseline.ipynb`            | UNet tự build, từ đầu                          |
| `v1_export.ipynb`              | Thêm cell xuất `.pth` + history JSON          |
| `v2.ipynb`                     | Tinh chỉnh augmentation                        |
| `v3.ipynb`                     | Thay loss function (Dice + BCE)               |
| `v4.ipynb`, `v4_5.ipynb`       | Thử nghiệm batch size / lr scheduler          |
| `v5.ipynb`                     | Thêm test-time augmentation                    |
| `v6_custom_backbone.ipynb`    | Encoder ResNet pretrained ImageNet  — decoder custom        |

---

## Yêu cầu

- Python 3.10+
- PyTorch 2.0+ (CPU hoặc CUDA — pip mặc định cài bản CPU)
- ~110 MB cho file weight `.pth` (tải riêng từ Releases)

---

## License

MIT — xem [`LICENSE`](LICENSE).
