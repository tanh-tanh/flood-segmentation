"""
Flask web server cho UNetPretrained dự đoán lũ (notebook v7b — ResNet34 backbone).
"""

import base64
import io
import json
import os
from typing import Any

from flask import Flask, jsonify, render_template, request
from PIL import Image

from predictor import FloodPredictor

# --------------------------------------------------------------------------- #
#  Paths & cấu hình                                                            #
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
WEIGHTS_PATH = os.path.join(MODELS_DIR, "custom_unet_resnet34_v7b.pth")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history_v7b.json")
TEST_METRICS_PATH = os.path.join(MODELS_DIR, "test_metrics.json")

ALLOWED_EXT = {"jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"}
MAX_BYTES = 32 * 1024 * 1024  # 32 MB

# --------------------------------------------------------------------------- #
#  Khởi tạo Flask & model                                                      #
# --------------------------------------------------------------------------- #
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

predictor: FloodPredictor | None = None
load_error: str | None = None

try:
    predictor = FloodPredictor(WEIGHTS_PATH, image_size=256)
    print(f"Loaded UNet weights from {WEIGHTS_PATH} on {predictor.device}")
except FileNotFoundError as exc:
    load_error = str(exc)
    print(f"[WARN] {load_error}")


# --------------------------------------------------------------------------- #
#  Helpers                                                                     #
# --------------------------------------------------------------------------- #
def allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_json(path: str) -> Any:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
#  Routes                                                                      #
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    model_ready = predictor is not None
    return render_template(
        "index.html",
        model_ready=model_ready,
        load_error=load_error,
    )


@app.route("/api/history")
def api_history():
    """Trả lịch sử huấn luyện cho Chart.js."""
    history = load_json(HISTORY_PATH)
    test_metrics = load_json(TEST_METRICS_PATH)
    return jsonify(
        {
            "history": history,
            "test_metrics": test_metrics,
            "available": history is not None,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if predictor is None:
        return jsonify({"success": False, "error": load_error or "Model chưa sẵn sàng."}), 503

    if "image" not in request.files:
        return jsonify({"success": False, "error": "Chưa gửi field 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Chưa chọn file."}), 400
    if not allowed(file.filename):
        return jsonify(
            {"success": False, "error": "Định dạng không hỗ trợ (chỉ JPG/PNG/BMP/WEBP/TIFF)."}
        ), 400

    raw = file.read()
    if len(raw) == 0:
        return jsonify({"success": False, "error": "File rỗng."}), 400

    try:
        result = predictor.predict(raw)
    except Exception as exc:    # noqa: BLE001
        return jsonify({"success": False, "error": f"Lỗi inference: {exc}"}), 500

    return jsonify(
        {
            "success": True,
            "original": pil_to_b64(result["resized"]),
            "mask": pil_to_b64(result["mask"]),
            "overlay": pil_to_b64(result["overlay"]),
            "stats": {
                "flood_ratio": result["flood_ratio"],
                "flood_percent": result["flood_ratio"] * 100.0,
                "mean_confidence": result["mean_confidence"],
                "image_size": result["image_size"],
                "device": str(predictor.device),
            },
        }
    )


# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\nFlood Detection Web App: http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=True)
