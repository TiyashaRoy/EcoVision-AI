
from flask import Flask, render_template

app = Flask(__name__)

# Homepage route
@app.route("/")
def home():
    return render_template("index.html")


# About route
@app.route("/about")
def about():
    return render_template("index.html")


# Application health check
@app.route("/health")
def health():
    return {
        "status": "success",
        "message": "EcoVision backend is running!"
    }


if __name__ == "__main__":
    app.run(debug=True)
