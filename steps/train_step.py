from zenml import step
from sklearn.model_selection import train_test_split
from src.model_trainer import ModelTrainer
import pandas as pd
from typing import Tuple
from zenml.client import Client
import mlflow
import time

client = Client()

print(client.active_stack.name)
print(client.active_stack.experiment_tracker.name)
print(client.active_stack.artifact_store.name)

experiment_tracker = client.active_stack.experiment_tracker
mlflow.set_tracking_uri(experiment_tracker.get_tracking_uri())


@step(
    experiment_tracker="goviral_mlflow_tracker_v2",
    enable_cache=False
)
def train_model(
    df: pd.DataFrame
) -> Tuple[
    object,
    pd.DataFrame,
    pd.Series,
    str
]:

    x = df.drop("performance_bucket_label", axis=1)
    y = df["performance_bucket_label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )

    start = time.time()

    trainer = ModelTrainer()
    model = trainer.train(
        x_train,
        y_train
    )

    # Replace with latest MLflow model URI
    model_uri = "models:/m-50b535db06b74c2bbc823380b839fe0d"

    print(f"MODEL URI: {model_uri}")

    end = time.time()

    training_time = end - start

    mlflow.log_metric(
        "training_time",
        training_time
    )

    mlflow.log_param(
        "model_name",
        "RandomForest"
    )

    mlflow.log_param(
        "random_state",
        42
    )

    return (
        model,
        x_test,
        y_test,
        model_uri
    )