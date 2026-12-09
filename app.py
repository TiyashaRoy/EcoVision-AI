
import os
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
from ai_edge_litert.interpreter import Interpreter
import database

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Initialize SQLite database
database.initialize_database()

# Model configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "waste_classifier.tflite")

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

ADVICE = {
    "cardboard": "Keep cardboard clean and dry. Flatten boxes before recycling.",
    "glass": "Separate glass carefully, rinse it, and follow local recycling rules.",
    "metal": "Clean metal cans and containers before placing them in the appropriate recycling bin.",
    "paper": "Keep paper clean and dry before recycling.",
    "plastic": "Check the plastic type and local recycling rules. Rinse containers before recycling.",
    "trash": "This item is classified as residual waste. Check local rules for special disposal."
}

# Load the LiteRT model
interpreter = None
input_details = None
output_details = None

try:
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("EcoVision AI model loaded successfully!")
except Exception as error:
    print("Model loading error:", error)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/scanner")
def scanner():
    return render_template("scanner.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": interpreter is not None,
        "database_connected": True
    })


@app.route("/predict", methods=["POST"])
def predict():

    if interpreter is None:
        return jsonify({"error": "AI model is not available."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Please select an image."}), 400

    try:
        image = Image.open(file).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        interpreter.set_tensor(
            input_details[0]["index"],
            image_array
        )

        interpreter.invoke()

        predictions = interpreter.get_tensor(
            output_details[0]["index"]
        )

        predicted_index = int(np.argmax(predictions[0]))
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = round(float(predictions[0][predicted_index]) * 100, 2)

        # Save successful prediction in SQLite
        database.save_prediction(predicted_class, confidence)

        return jsonify({
            "category": predicted_class,
            "confidence": confidence,
            "advice": ADVICE[predicted_class],
            "message": "Image classified successfully!"
        })

    except Exception as error:
        return jsonify({
            "error": "Could not process image.",
            "details": str(error)
        }), 500


# Prediction history API
@app.route("/api/history")
def prediction_history():
    records = database.get_all_predictions()
    return jsonify(records)


# Analytics API
@app.route("/api/analytics")
def analytics():
    data = database.get_analytics()
    return jsonify(data)


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image is too large. Maximum allowed size is 8 MB."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)


# Analytics Dashboard page
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")
