# Notebooks — Tiến hoá model qua các phiên bản

Mỗi notebook là một bước thử nghiệm. Phiên bản cuối cùng (`v7`) tốt nhất được dùng cho
web app trong [`../webapp/`](../webapp/).

| File                          | Backbone        | Loss            | Đặc điểm                                 |
|------------------------------|----------------|----------------|-----------------------------------------|
| `v1_baseline.ipynb`          | UNet tự build   | CrossEntropy    | Baseline ban đầu                         |
| `v1_export.ipynb`            | (same as v1)    | CrossEntropy    | Thêm cell xuất `.pth` + history JSON   |
| `v2.ipynb`                   | UNet tự build   | CrossEntropy    | Tinh chỉnh data augmentation             |
| `v3.ipynb`                   | UNet tự build   | Dice + BCE      | Đổi loss để xử lý class imbalance        |
| `v4.ipynb`                   | UNet tự build   | Dice + BCE      | Thử batch size / lr scheduler            |
| `v4_5.ipynb`                 | UNet tự build   | Dice + BCE      | Tiếp tục tinh chỉnh v4                   |
| `v5.ipynb`                   | UNet tự build   | Dice + BCE      | Test-time augmentation                   |
| **`v6_custom_backbone.ipynb`** | **ResNet34 (PT)** | **Dice + BCE** | **Decoder custom — production version**  |

## Lưu ý kích thước file

- `v4.ipynb`, `v4_5.ipynb`, `v5.ipynb` ~ 7–8 MB vì chứa output cells
  (plot/preview embedded). Nếu muốn repo gọn hơn, có thể strip output bằng
  [`nbstripout`](https://github.com/kynan/nbstripout):

  ```powershell
  pip install nbstripout
  nbstripout v4.ipynb v4_5.ipynb v5.ipynb
  ```

- Các notebook đã sạch output (`v6`, `v7`, `v7b`) chỉ ~30 KB.

## Cách chạy

Các notebook viết cho **Kaggle / Colab** (dataset path `/kaggle/input/...`).
Khi chạy local, đổi `DATA_DIR` ở cell đầu sang đường dẫn dataset của bạn.

Dataset gốc: [Floodnet (Kaggle)](https://www.kaggle.com/datasets/) — xem header
của từng notebook để biết link chính xác.

# Bảng kết quả
| File                          | method        | IoU            | Lý do                                 |
|------------------------------|----------------|----------------|-----------------------------------------|
| `v1_baseline.ipynb`          | UNet  | 0.791    | Baseline ban đầu                         |
| `v2.ipynb`                   | UNet  + Preprocess   | 0.7687    | ColorJitter phá hủy đặc trưng màu của lũ -> Recall giảm mạnh             |
| `v3.ipynb`                   | UNet  + GraphTransformerBottleneck   | 0.7692      | Global attention tại bottleneck -> bỏ sót vùng lũ nhỏ/biên        |
| `v4.ipynb`                   | UNet + attetion gate   | 0.7713      | Attention Gate đang suppress quá nhiều skip features -> model dè dặt hơn -> bỏ sót vùng lũ.            |
| `v4_5.ipynb`                 | UNet  + preprocess + attention gate   | 0.7432      | Dropout2d=0.2 tại bottleneck + augmentation + attention = quá nhiều "nhiễu" trong training
                   |
| `v5.ipynb`                   | UNet + attetion gate + graphtransformerbottleneck   | 0.7481      | GraphTransformer (global) + AttentionGate (local) xung đột + quá nhiều tham số                   |
| `v6_custom_backbone.ipynb` | Unet + custombackbone | 0.8132 | Vì có sẵn encoder preweight nên sẽ cải thiện kết quả ở bài toán dataset bé  |