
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
    "cardboard": {
        "recommendation": "Cardboard is generally recyclable when clean and dry.",
        "preparation": [
            "Remove plastic packaging and tape where practical.",
            "Flatten cardboard boxes.",
            "Keep cardboard away from moisture and food contamination."
        ],
        "disposal": "Place clean cardboard in the designated paper and cardboard recycling stream. Check local collection rules."
    },

    "glass": {
        "recommendation": "Glass containers may be recyclable through designated glass collection systems.",
        "preparation": [
            "Empty the container.",
            "Rinse away food or liquid residue.",
            "Keep broken glass separate and handle it carefully."
        ],
        "disposal": "Use a designated glass recycling collection point. Not all glass products, such as mirrors and ceramics, belong in bottle recycling."
    },

    "metal": {
        "recommendation": "Metal cans and containers can often be recycled.",
        "preparation": [
            "Empty food and beverage containers.",
            "Rinse away leftover residue.",
            "Keep sharp edges safely contained."
        ],
        "disposal": "Place accepted metal containers in the designated metal recycling stream."
    },

    "paper": {
        "recommendation": "Clean paper can often be recycled into new paper products.",
        "preparation": [
            "Keep paper clean and dry.",
            "Remove non-paper materials where practical.",
            "Avoid mixing heavily soiled or greasy paper with recyclable paper."
        ],
        "disposal": "Place accepted paper in the designated paper recycling collection."
    },

    "plastic": {
        "recommendation": "Some plastic containers can be recycled depending on their material and local facilities.",
        "preparation": [
            "Empty the container.",
            "Rinse away leftover contents.",
            "Check the recycling symbol and plastic type.",
            "Separate caps and labels if local rules require it."
        ],
        "disposal": "Place only locally accepted plastic types in the designated recycling stream."
    },

    "trash": {
        "recommendation": "This item is classified as residual waste and may not be accepted in standard recycling streams.",
        "preparation": [
            "Check whether the item can be reused.",
            "Separate any recyclable components where practical.",
            "Keep hazardous materials out of ordinary household waste."
        ],
        "disposal": "Follow local municipal disposal instructions. Use designated collection services for hazardous or electronic waste."
    }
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
    "advice": ADVICE.get(predicted_class, {
        "recommendation": "No recommendation available.",
        "preparation": [],
        "disposal": "Please follow your local waste disposal guidelines."
    }),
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
