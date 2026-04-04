from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import tempfile
import base64

app = Flask(__name__)
CORS(app)

model = YOLO("best.pt")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return {"error": "No image"}, 400

    file = request.files["image"]

    img_bytes = file.read()
    npimg = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    results = model(img)

    # 🔥 hitung jumlah jerawat
    count = len(results[0].boxes)

    # gambar hasil
    result_img = results[0].plot()

    _, buffer = cv2.imencode(".jpg", result_img)
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "count": count,
        "image": img_base64
    }

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)