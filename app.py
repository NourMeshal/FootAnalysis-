from flask import Flask, request, jsonify
import keras
import numpy as np
from PIL import Image
from keras.applications.efficientnet import preprocess_input

model = keras.models.load_model("best_model.keras")
class_names = ["Abnormal(Ulcer)", "Normal(Healthy skin)"]

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]
    img = Image.open(file).convert("RGB").resize((224, 224))
    arr = np.array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    pred = model.predict(arr)
    class_index = int(np.argmax(pred))
    confidence = float(np.max(pred))
    return jsonify({
        "prediction": class_names[class_index],
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
