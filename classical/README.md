# classical — Flood Detection (OpenCV)

Phát hiện vùng ngập bằng các kỹ thuật xử lý ảnh cổ điển (HSV thresholding,
morphology) — **không cần deep learning, không cần GPU**.

Dùng làm baseline để so sánh với UNet trong [`../webapp/`](../webapp/).

## Cài đặt & chạy

```powershell
pip install -r requirements.txt
python app.py
```

Mở <http://localhost:5000>, upload ảnh.

## Hạn chế

- Phụ thuộc nhiều vào điều kiện sáng và màu của ảnh.
- Dễ nhầm mặt đường ướt / mái nhà xám với nước.
- Không học được đặc trưng phức tạp — nên dùng làm baseline thôi.
