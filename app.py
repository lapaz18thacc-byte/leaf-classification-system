from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

model = tf.keras.models.load_model("leaf_model.keras")

with open("class_names.txt", "r") as f:
    class_names = f.read().splitlines()

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            image_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(image_path)

            img = Image.open(image_path).convert("RGB")
            img = img.resize((224, 224))

            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            result = model.predict(img_array)

            predicted_index = np.argmax(result)
            prediction = class_names[predicted_index]
            confidence = round(100 * np.max(result), 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path
    )

if __name__ == "__main__":
    app.run(debug=True, port=5000)
