from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os
import time

app = Flask(__name__)
MODEL_PATH = "shared/model.pkl"

def load_model():
    while not os.path.exists(MODEL_PATH):
        print("Ожидание файла модели...")
        time.sleep(5)
    return joblib.load(MODEL_PATH)

model = None

@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        model = load_model()
        
    try:
        data = request.json
        df_input = pd.DataFrame([data])
        
        probability = model.predict_proba(df_input)[0][1]
        prediction = int(probability > 0.5)
        
        return jsonify({
            'prediction': prediction,
            'probability': probability
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)