import pandas as pd
import pickle
from sklearn.metrics import r2_score, mean_absolute_error,mean_squared_error
from src.mlflow_utils.track import track_training
from src.mlflow_utils.model_registry import save_model

# --------------------------
# 1️⃣ Load your preprocessor and model
# --------------------------
with open("artifacts/preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

with open("artifacts/model.pkl", "rb") as f:
    model = pickle.load(f)

# --------------------------
# 2️⃣ Load your test data
# --------------------------
test_df = pd.read_csv("artifacts/test.csv")

# Replace 'target' with your actual target column name (for example: 'label' or 'Outcome')
target_col = "math_score"  

X_test = test_df.drop(columns=['math_score'])
y_test = test_df['math_score']

# --------------------------
# 3️⃣ Transform your data
# --------------------------
X_test_transformed = preprocessor.transform(X_test)

# --------------------------
# 4️⃣ Predict and calculate metrics
# --------------------------
y_pred = model.predict(X_test_transformed)

metrics = {
    "r2score": r2_score(y_test, y_pred),
    "mean_square": mean_squared_error(y_test, y_pred),
    "mean_absolute": mean_absolute_error(y_test, y_pred)
}

# --------------------------
# 5️⃣ Define parameters (example)
# --------------------------
params = {"learning_rate": 0.01, "epochs": 50}

# --------------------------
# 6️⃣ Log with MLflow
# --------------------------
track_training(params, metrics, model, experiment_name="StudentPerfomance")
save_model(model, "stunent_model", experiment_name="student_perfomance")

print("✅ MLflow logging completed successfully!")
