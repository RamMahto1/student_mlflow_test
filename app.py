from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load preprocessor and model
preprocessor_path = "artifacts/preprocessor.pkl"
model_path = "artifacts/model.pkl"

with open(preprocessor_path, 'rb') as f:
    preprocessor = pickle.load(f)

with open(model_path, 'rb') as f:
    model = pickle.load(f)

# Load feature names dynamically (if available)
try:
    feature_names = preprocessor.feature_names_in_
except AttributeError:
    feature_names = []  # fallback if not available

@app.route('/')
def home():
    return render_template('index.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect form data
        form_data = request.form.to_dict()
        df = pd.DataFrame([form_data])

        # Convert numeric fields (Flask forms are string by default)
        df = df.apply(pd.to_numeric, errors='ignore')

        # Preprocess and predict
        input_transformed = preprocessor.transform(df)
        prediction = model.predict(input_transformed)

        # Round result for display
        pred_value = round(float(prediction[0]), 2)

        return render_template(
            'index.html',
            features=feature_names,
            prediction_text=f"Predicted Value: {pred_value}"
        )

    except Exception as e:
        return render_template(
            'index.html',
            features=feature_names,
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == '__main__':
    app.run(debug=True)
