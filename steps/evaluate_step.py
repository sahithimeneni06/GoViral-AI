from zenml.client import Client
from zenml import step
from src.model_evaluator import ModelEvaluator
import mlflow
from typing import Tuple

client = Client()

experiment_tracker = (
    client.active_stack.experiment_tracker
)

mlflow.set_tracking_uri(
    experiment_tracker.get_tracking_uri()
)

@step(
    experiment_tracker="goviral_mlflow_tracker_v2",
    enable_cache=False
)
def evaluation(
    model,
    x_test,
    y_test
) -> Tuple[float, dict]:
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(
        model,
        x_test,
        y_test
    )

    return (
        metrics["accuracy"],
        metrics
    )