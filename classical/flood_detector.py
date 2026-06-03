"""
flood_detector.py
-----------------
Phát hiện vùng lũ lụt trong ảnh bằng phân tích màu sắc và kết cấu ảnh.
Hỗ trợ nhiều loại nước: nước trong, nước đục (phù sa), nước tối.
"""

import cv2
import numpy as np


class FloodDetector:
    """Lớp phát hiện lũ lụt từ ảnh RGB/BGR."""

    # Ngưỡng tối thiểu của vùng phát hiện (% diện tích ảnh)
    MIN_REGION_RATIO = 0.0003

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def detect(self, image: np.ndarray):
        """
        Phát hiện vùng lũ trong ảnh.

        Parameters
        ----------
        image : np.ndarray
            Ảnh BGR (đọc bằng cv2.imread).

        Returns
        -------
        result_img : np.ndarray
            Ảnh gốc với overlay đánh dấu vùng lũ.
        stats : dict
            Thống kê kết quả phát hiện.
        """
        h, w = image.shape[:2]

        # ── Resize để xử lý nhanh hơn với ảnh lớn ──────────────────────
        proc, scale = self._resize_for_processing(image)
        ph, pw = proc.shape[:2]

        # ── Tạo mask lũ ─────────────────────────────────────────────────
        flood_mask = self._build_flood_mask(proc, ph, pw)

        # ── Khôi phục kích thước gốc ────────────────────────────────────
        if scale < 1.0:
            flood_mask = cv2.resize(flood_mask, (w, h),
                                    interpolation=cv2.INTER_NEAREST)

        # ── Tìm contour hợp lệ ──────────────────────────────────────────
        contours = self._get_valid_contours(flood_mask, h, w)

        # ── Tạo mask cuối từ contour ────────────────────────────────────
        final_mask = np.zeros((h, w), dtype=np.uint8)
        if contours:
            cv2.fillPoly(final_mask, contours, 255)

        # ── Tính thống kê ───────────────────────────────────────────────
        flood_px = int(np.sum(final_mask > 0))
        flood_pct = round((flood_px / (h * w)) * 100, 2)
        sev_idx = self._severity_index(flood_pct)

        # ── Vẽ kết quả ──────────────────────────────────────────────────
        result_img = self._visualize(image, final_mask, contours)

        stats = {
            "flood_percentage": flood_pct,
            "flood_pixels": flood_px,
            "total_pixels": h * w,
            "num_regions": len(contours),
            "image_size": f"{w}×{h}",
            "severity_index": sev_idx,
            "severity_label": ["Nhẹ", "Trung bình",
                               "Nghiêm trọng", "Rất nghiêm trọng"][sev_idx],
            "severity_color": ["#22c55e", "#f59e0b",
                               "#ef4444", "#991b1b"][sev_idx],
            "severity_emoji": ["🟢", "🟡", "🔴", "🔴"][sev_idx],
        }
        return result_img, stats

    # ------------------------------------------------------------------ #
    #  Mask Generation                                                     #
    # ------------------------------------------------------------------ #

    def _build_flood_mask(self, img, h, w):
        """Tạo mask nhị phân cho vùng nước/lũ."""
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        b = img[:, :, 0].astype(np.float32)
        g = img[:, :, 1].astype(np.float32)
        r = img[:, :, 2].astype(np.float32)

        # ─────────────────────────────────────────────────────────────── #
        # 1. Nước xanh trong (sông, hồ, lũ sạch)
        m_blue = cv2.inRange(hsv,
                             np.array([92, 35, 25]),
                             np.array([140, 255, 255]))

        # 2. Nước tối / sâu
        m_dark = cv2.inRange(hsv,
                             np.array([85, 10, 5]),
                             np.array([145, 160, 105]))

        # 3. Nước phù sa / bùn – màu nâu/vàng nâu (phổ biến nhất trong lũ)
        m_muddy = cv2.inRange(hsv,
                              np.array([7, 35, 20]),
                              np.array([32, 255, 235]))

        # 4. Nước đục / xám nâu
        m_turbid = cv2.inRange(hsv,
                               np.array([0, 5, 35]),
                               np.array([180, 48, 195]))

        # 5. Kênh màu: Xanh lam chiếm ưu (nước trong)
        m_bdom = ((b > r + 12) & (b > g + 8) & (b > 35)).astype(np.uint8) * 255

        # 6. Kênh màu: Nâu đỏ chiếm ưu (nước phù sa)
        m_brown = (
            (r > b + 18) & (r > 45) & (g > 35) &
            (hsv[:, :, 1] > 25) & (hsv[:, :, 0] < 38)
        ).astype(np.uint8) * 255

        # ─────────────────────────────────────────────────────────────── #
        # Phân tích kết cấu: nước có bề mặt mịn (gradient thấp)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        lap_abs = np.abs(cv2.Laplacian(blurred, cv2.CV_32F))
        lap_smooth = cv2.GaussianBlur(lap_abs, (25, 25), 0)
        lap_norm = np.clip(lap_smooth / (lap_smooth.max() + 1e-6) * 255,
                           0, 255).astype(np.uint8)
        smooth_mask = (lap_norm < 55).astype(np.uint8) * 255

        # ─────────────────────────────────────────────────────────────── #
        # Tổng hợp:
        #  • Màu mạnh   → luôn đưa vào mask
        #  • Màu yếu    → chỉ đưa vào khi bề mặt mịn (tránh nhầm đất/nhà)
        strong = m_blue.copy()
        for m in [m_muddy, m_bdom, m_brown]:
            strong = cv2.bitwise_or(strong, m)

        weak = m_dark.copy()
        weak = cv2.bitwise_or(weak, m_turbid)
        weak_confirmed = cv2.bitwise_and(weak, smooth_mask)

        combined = cv2.bitwise_or(strong, weak_confirmed)

        # ─────────────────────────────────────────────────────────────── #
        # Làm sạch hình thái học
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close, iterations=3)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k_open,  iterations=2)

        return combined

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _resize_for_processing(self, img, max_dim=1024):
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return img.copy(), 1.0
        scale = max_dim / max(h, w)
        resized = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        return resized, scale

    def _get_valid_contours(self, mask, h, w):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(150, h * w * self.MIN_REGION_RATIO)
        return [c for c in contours if cv2.contourArea(c) > min_area]

    def _severity_index(self, pct):
        if pct < 5:
            return 0
        elif pct < 20:
            return 1
        elif pct < 45:
            return 2
        return 3

    # ------------------------------------------------------------------ #
    #  Visualization                                                       #
    # ------------------------------------------------------------------ #

    def _visualize(self, image, mask, contours):
        result = image.copy()
        if mask.sum() == 0:
            return result

        # ── Tạo lớp highlight màu xanh dương cho vùng lũ ───────────────
        blue_layer = np.zeros_like(image)
        blue_layer[mask > 0] = [200, 100, 30]  # BGR: xanh nhạt

        # Pha trộn với ảnh gốc
        blended = cv2.addWeighted(image, 0.55, blue_layer, 0.45, 0)

        # Chỉ áp lên vùng lũ, giữ nguyên phần còn lại
        mask3 = np.stack([mask, mask, mask], axis=2) > 0
        result = np.where(mask3, blended, image).astype(np.uint8)

        # ── Viền contour với hiệu ứng glow ─────────────────────────────
        if contours:
            cv2.drawContours(result, contours, -1, (0, 140, 200), 6)   # glow
            cv2.drawContours(result, contours, -1, (0, 235, 255), 2)   # viền chính

        return result
