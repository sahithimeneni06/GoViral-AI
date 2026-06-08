from zenml import pipeline
from zenml.config import DockerSettings

from zenml.integrations.constants import MLFLOW
from zenml.integrations.mlflow.services import MLFlowDeploymentService

from steps.ingest_step import ingest_data
from steps.clean_step import clean_data
from steps.feature_step import feature_eng
from steps.train_step import train_model
from steps.evaluate_step import evaluation

from pipelines.utils import (
    deployment_trigger_step,
    mlflow_model_deployer_step,
    predictor_step,
    MIN_ACCURACY,
)

docker_settings = DockerSettings(
    required_integrations=[MLFLOW]
)


@pipeline(
    enable_cache=False,
    settings={"docker": docker_settings}
)
def deployment_pipeline():

    df = ingest_data(
        data_path="data/raw/Instagram_Analytics.csv"
    )

    clean_df = clean_data(df)

    feature_df = feature_eng(clean_df)

    model, x_test, y_test, model_uri = train_model(
        feature_df
    )

    accuracy, metrics = evaluation(
        model=model,
        x_test=x_test,
        y_test=y_test
    )

    deploy_decision = deployment_trigger_step(
        accuracy=accuracy,
        min_accuracy=MIN_ACCURACY
    )

    mlflow_model_deployer_step(
        model_uri=model_uri,
        deploy_decision=deploy_decision,
        workers=1,
        timeout=120
    )


@pipeline(
    enable_cache=False,
    settings={"docker": docker_settings}
)
def inference_pipeline(
    service: MLFlowDeploymentService,
    input_data
):

    predictor_step(
        service=service,
        input_data=input_data
    )