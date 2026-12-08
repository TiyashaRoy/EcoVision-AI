import os
import io
import numpy as np
import tensorflow as tf

from PIL import Image
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# AI model location
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "waste_classifier.keras"
)


# Alphabetical order used by image_dataset_from_directory
CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Load trained model if available
model = None

if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("EcoVision AI model loaded successfully!")
else:
    print("AI model not found. Add the trained model to the model folder.")


@app.route("/")
def home():
    return render_template("index.html")
    @app.route("/scanner")
def scanner():
    return render_template("scanner.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "success",
        "message": "EcoVision backend is running!",
        "model_loaded": model is not None
    })


@app.route("/predict", methods=["POST"])

@app.route("/predict", methods=["POST"])
def predict():

    if model is None:
        return jsonify({
            "error": "AI model is not available. Please check the model folder."
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "Please upload an image."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No image selected."}), 400

    recycling_advice = {
        "cardboard": "Keep cardboard clean and dry. Flatten boxes before placing them in paper recycling.",
        "glass": "Separate glass items carefully. Rinse containers and follow your local glass recycling rules.",
        "metal": "Clean metal cans and containers before placing them in the appropriate recycling bin.",
        "paper": "Keep paper clean and dry. Recycle newspapers, notebooks and other accepted paper products.",
        "plastic": "Check the plastic type and local recycling rules. Rinse accepted containers before recycling.",
        "trash": "This item was classified as residual waste. Check whether your local waste facility accepts it for special disposal."
    }

    try:
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(predictions[predicted_index]) * 100

        return jsonify({
            "category": predicted_class,
            "confidence": round(confidence, 2),
            "advice": recycling_advice.get(
                predicted_class,
                "Follow your local waste segregation guidelines."
            ),
            "message": "Image classified successfully!"
        })

    except Exception:
        return jsonify({
            "error": "Unable to process this image. Please upload a valid image."
        }), 400



@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image is too large. Maximum size is 8 MB."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)
