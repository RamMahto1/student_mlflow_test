# File: track.py

import mlflow
import mlflow.sklearn

def track_training(params: dict, metrics: dict, model, experiment_name="Default"):
    """
    Tracks ML training parameters, metrics, and model in MLflow.

    params: dict of training parameters (e.g., learning rate, epochs)
    metrics: dict of performance metrics (e.g., accuracy, f1_score)
    model: trained ML model object
    experiment_name: MLflow experiment name
    """
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    # Start a new MLflow run
    with mlflow.start_run():
        # Log all parameters
        for key, value in params.items():
            mlflow.log_param(key, value)
        
        # Log all metrics
        for key, value in metrics.items():
            mlflow.log_metric(key, value)
        
        # Log the trained model
        mlflow.sklearn.log_model(model, "model")
