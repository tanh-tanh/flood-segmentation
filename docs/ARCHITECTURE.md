# Kiến trúc & tiến hoá model

Tài liệu này mô tả lý do thay đổi giữa các phiên bản notebook trong
[`../notebooks/`](../notebooks/).

## Bài toán

Binary semantic segmentation: với mỗi ảnh RGB (256×256), dự đoán mặt nạ
(mask) đánh dấu pixel nào là vùng ngập lũ. Output là 2 lớp:
`0 = background`, `1 = flood`.

## Pipeline chung

```
Image (any size)
    │
    ▼  resize 256×256, normalize (ImageNet mean/std từ v7 trở đi)
Tensor (1, 3, 256, 256)
    │
    ▼  Model
Logits (1, 2, 256, 256)
    │
    ▼  softmax + argmax (hoặc threshold 0.5 trên channel 1)
Mask (256, 256) ∈ {0,1}
```

## v1 — UNet baseline

- UNet tự build (encoder + decoder đối xứng, mỗi level 2× Conv-BN-ReLU)
- Loss: CrossEntropy
- Optimizer: Adam(lr=1e-3)
- Vấn đề: class imbalance — phần lớn pixel là background → model bias về 0.

## v2 — Augmentation

Bổ sung horizontal/vertical flip + random rotation. Cải thiện nhẹ.

## v3 — Đổi loss

Đổi sang **Dice + BCE** để giảm ảnh hưởng của class imbalance. Dice loss
trực tiếp tối ưu IoU.

## v4 / v4.5 — Tinh chỉnh hyperparameter

Thử batch size 8/16/32, lr scheduler ReduceLROnPlateau. v4.5 = retrain v4
với scheduler tốt hơn.

## v5 — Test-time augmentation (TTA)

Predict trên ảnh gốc + flip ngang/dọc, trung bình mask → mask cuối cùng.
Tăng IoU ~1–2 điểm nhưng inference chậm 4×.

## v6 — Pretrained encoder & decoder

- Encoder: ResNet34 (pretrained), 5 stages output
  `[64, 64, 128, 256, 512]` channels
- Decoder: 4 block `ConvTranspose2d → ConvBlock`, mỗi block concat skip
  từ stage tương ứng của encoder
- Decoder channels: `(256, 128, 64, 64)`
- `final_up`: thêm 1 ConvTranspose để khôi phục từ 1/2 → đầy đủ độ phân giải
- Output head: `Conv2d 1×1 → 2 lớp`

Đây là phiên bản **production** dùng cho web app. Code trong
[`../webapp/model.py`](../webapp/model.py).

## Bài học

1. **Loss function quan trọng hơn architecture** — chuyển BCE → Dice+BCE
   cải thiện nhiều hơn việc thêm block.
2. **Pretrained encoder** là buff lớn nhất — nhảy IoU đáng kể giữa v6 và v7.
3. **Normalize đúng** với pretrained backbone — phải khớp ImageNet stats,
   nếu không pretrained weights vô dụng.
4. **TTA giúp ít, tốn kém** — chỉ bật khi cần thêm 1 chút accuracy.
