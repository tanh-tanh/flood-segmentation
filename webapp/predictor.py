"""
Wrapper load UNetPretrained (v7b) và dự đoán mask cho 1 ảnh upload.
"""

import io
import os
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import UNetPretrained

# ImageNet normalization — khớp với quá trình training v7b
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class FloodPredictor:
    def __init__(
        self,
        weights_path: str,
        image_size: int = 256,
        device: str | None = None,
    ) -> None:
        self.image_size = image_size
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Khởi tạo kiến trúc v7b (pretrained=False — chỉ load weights từ .pth)
        self.model = UNetPretrained(
            n_classes=2,
            encoder_name="resnet34",
            pretrained=False,
        ).to(self.device)

        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Không tìm thấy file weight: {weights_path}.\n"
                "Hãy chạy notebook v7b, tải file `custom_unet_resnet34_v7b.pth` rồi "
                "đặt vào thư mục `models/`."
            )

        # weights_only=False để tương thích PyTorch >= 2.6
        state = torch.load(weights_path, map_location=self.device, weights_only=False)
        # notebook lưu dict chứa model_state_dict
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        self.model.load_state_dict(state)
        self.model.eval()

    # ------------------------------------------------------------------ #

    def _preprocess(self, pil_img: Image.Image) -> Tuple[torch.Tensor, Image.Image]:
        pil_img = pil_img.convert("RGB")
        resized = pil_img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.asarray(resized).astype(np.float32) / 255.0   # H,W,3  ∈ [0,1]
        # ImageNet normalize — bắt buộc vì encoder được train với normalize này
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD             # H,W,3
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # 1,3,H,W
        return tensor.to(self.device), resized

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, image_bytes: bytes) -> dict:
        """
        Trả về:
            - resized        : PIL Image (RGB) ảnh đã resize 256×256
            - mask           : PIL Image (RGBA) vùng lũ tô đỏ trong suốt
            - overlay        : PIL Image ảnh gốc + mask
            - flood_ratio    : tỉ lệ pixel lũ / tổng pixel
            - mean_confidence: confidence trung bình trên vùng dự đoán là lũ
            - image_size     : kích thước inference
        """
        pil_img = Image.open(io.BytesIO(image_bytes))
        tensor, resized = self._preprocess(pil_img)

        logits = self.model(tensor)                 # 1,2,H,W
        probs = F.softmax(logits, dim=1)
        flood_prob = probs[0, 1].cpu().numpy()       # H,W
        mask = (flood_prob > 0.5).astype(np.uint8)   # H,W ∈ {0,1}

        flood_ratio = float(mask.sum()) / mask.size

        # mask RGBA: vùng lũ đỏ alpha 160, ngoài hoàn toàn trong suốt
        rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
        rgba[..., 0] = 255 * mask   # R
        rgba[..., 3] = 160 * mask   # A
        mask_pil = Image.fromarray(rgba, mode="RGBA")

        # overlay
        overlay = resized.convert("RGBA")
        overlay.alpha_composite(mask_pil)

        # confidence trung bình trên vùng dự đoán là lũ
        if mask.sum() > 0:
            mean_conf = float(flood_prob[mask == 1].mean())
        else:
            mean_conf = 0.0

        return {
            "resized": resized,
            "mask": mask_pil,
            "overlay": overlay,
            "flood_ratio": flood_ratio,
            "mean_confidence": mean_conf,
            "image_size": self.image_size,
        }
