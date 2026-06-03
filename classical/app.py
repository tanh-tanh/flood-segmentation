"""
app.py
------
Flask web server cho ứng dụng phát hiện lũ lụt.
"""

import base64
import io
import os

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from flood_detector import FloodDetector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB tối đa

detector = FloodDetector()

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def img_to_base64(img: np.ndarray, quality: int = 88) -> str:
    """Chuyển ảnh OpenCV sang chuỗi base64 JPEG."""
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────── #
#  Routes                                                                  #
# ─────────────────────────────────────────────────────────────────────── #


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect", methods=["POST"])
def detect():
    # Kiểm tra file
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Không có ảnh được gửi lên."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"success": False, "error": "Chưa chọn file."}), 400

    if not allowed_file(file.filename):
        return jsonify(
            {"success": False,
             "error": "Định dạng file không hỗ trợ. Vui lòng dùng JPG, PNG, BMP hoặc WebP."}
        ), 400

    # Đọc ảnh
    raw = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"success": False,
                        "error": "Không thể giải mã ảnh. File có thể bị lỗi."}), 400

    # Phát hiện lũ
    try:
        result_img, stats = detector.detect(img)
    except Exception as exc:
        return jsonify({"success": False,
                        "error": f"Lỗi xử lý: {str(exc)}"}), 500

    return jsonify({
        "success": True,
        "original": img_to_base64(img),
        "result":   img_to_base64(result_img),
        "stats":    stats,
    })


# ─────────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🌊  Flood Detection Server đang chạy tại  http://localhost:{port}\n")
    app.run(debug=True, port=port)
