import numpy as np
import pandas as pd

from typing import Annotated, Optional

from zenml import step

from zenml.integrations.mlflow.services import (
    MLFlowDeploymentService,
    MLFlowDeploymentConfig,
)

from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)

from zenml.models.v2.misc.service import ServiceType


PIPELINE_NAME = "goviral_deployment_pipeline"
MODEL_NAME = "goviral_classifier"
DEPLOYMENT_NAME = "goviral_predictor"

MIN_ACCURACY = 0.80
DEPLOYMENT_TIMEOUT = 120


@step
def deployment_trigger_step(
    accuracy: float,
    min_accuracy: float = MIN_ACCURACY,
) -> bool:

    print(f"Accuracy: {accuracy}")

    return accuracy >= min_accuracy


@step(enable_cache=False)
def mlflow_model_deployer_step(
    model_uri: str,
    deploy_decision: bool,
    workers: int = 1,
    timeout: int = DEPLOYMENT_TIMEOUT,
) -> Optional[MLFlowDeploymentService]:

    if not deploy_decision:
        print("Deployment skipped.")
        return None

    model_deployer = (
        MLFlowModelDeployer.get_active_model_deployer()
    )

    config = MLFlowDeploymentConfig(
        model_name=MODEL_NAME,
        model_uri=model_uri,
        workers=workers,
        timeout=timeout,
        pipeline_name=PIPELINE_NAME,
        pipeline_step_name="mlflow_model_deployer_step",
        service_name=DEPLOYMENT_NAME,
    )

    service_type = ServiceType(
        type="prediction",
        flavor="mlflow",
        name="MLflow Prediction Service"
    )

    service = model_deployer.deploy_model(
        config=config,
        service_type=service_type,
        replace=False,
        continuous_deployment_mode=False,
        timeout=timeout,
    )

    print(f"Deployment started: {service}")

    return service


def get_service():

    model_deployer = (
        MLFlowModelDeployer.get_active_model_deployer()
    )

    services = model_deployer.find_model_server(
        pipeline_name=PIPELINE_NAME,
        model_name=MODEL_NAME,
        running=True,
    )

    if len(services) == 0:
        return None

    return services[0]


@step(enable_cache=False)
def predictor_step(
    service: MLFlowDeploymentService,
    input_data: pd.DataFrame,
) -> Annotated[np.ndarray, "prediction"]:

    prediction = service.predict(input_data)

    print("Prediction:", prediction)

    return prediction