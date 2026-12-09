
import os
import numpy as np

from PIL import Image
from flask import Flask, render_template, request, jsonify
from ai_edge_litert.interpreter import Interpreter

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# TFLite model location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "waste_classifier.tflite")

# Class order from model training
CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Load LiteRT model
interpreter = None
input_details = None
output_details = None

if os.path.exists(MODEL_PATH):
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("EcoVision LiteRT model loaded successfully!")
else:
    print("TFLite model not found:", MODEL_PATH)


# Recycling advice
RECYCLING_ADVICE = {
    "cardboard": "Keep cardboard clean and dry. Flatten boxes before placing them in paper recycling.",
    "glass": "Separate glass items carefully. Rinse containers and follow your local glass recycling rules.",
    "metal": "Clean metal cans and containers before placing them in the appropriate recycling bin.",
    "paper": "Keep paper clean and dry. Recycle newspapers, notebooks and other accepted paper products.",
    "plastic": "Check the plastic type and local recycling rules. Rinse accepted containers before recycling.",
    "trash": "This item was classified as residual waste. Check whether your local waste facility accepts it for special disposal."
}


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
        "model_loaded": interpreter is not None
    })


@app.route("/predict", methods=["POST"])
def predict():

    if interpreter is None:
        return jsonify({
            "error": "AI model is not available."
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "Please upload an image."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No image selected."}), 400

    try:
        # Read and prepare image
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        # Run LiteRT prediction
        interpreter.set_tensor(
            input_details[0]["index"],
            image_array
        )

        interpreter.invoke()

        predictions = interpreter.get_tensor(
            output_details[0]["index"]
        )[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = CLASS_NAMES[predicted_index]

        confidence = float(predictions[predicted_index]) * 100

        return jsonify({
            "category": predicted_class,
            "confidence": round(confidence, 2),
            "advice": RECYCLING_ADVICE[predicted_class],
            "message": "Image classified successfully!"
        })

    except Exception as error:
        print("Prediction error:", error)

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
