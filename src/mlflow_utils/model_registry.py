# File: model_registry.py

import mlflow
import mlflow.sklearn

def save_model(model, model_name="default_model", experiment_name="Default"):
    """
    Save a model in MLflow under a specific experiment.
    """
    mlflow.set_experiment(experiment_name)
    mlflow.sklearn.log_model(model, model_name)
    print(f"Model saved in MLflow under experiment '{experiment_name}'.")

def load_model(model_uri: str):
    """
    Load a model from MLflow using model URI.
    Example URI: "runs:/<run_id>/model" or "models:/<model_name>/1"
    """
    return mlflow.sklearn.load_model(model_uri)
