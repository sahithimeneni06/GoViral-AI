import click
import pandas as pd
from pipelines.deployment_pipeline import (deployment_pipeline, inference_pipeline)
from pipelines.utils import get_service

DEPLOY = "deploy"
PREDICT = "predict"
DEPLOY_AND_PREDICT = "deploy_and_predict"
@click.command()
@click.option(
    "--config",
    default = DEPLOY,
    help = "deploy or predict or deploy_and_predict"
)
def main(config):
    if config==DEPLOY:
        deployment_pipeline()
        print("Deployment pipeline completed.")
    elif config==PREDICT:
        service = get_service()
        if service is None:
            raise RuntimeError("No deployed servicce found.")
        sample = pd.DataFrame([
    {
        "account_type": 0,
        "follower_count": 150000,
        "media_type": 1,
        "content_category": 2,
        "traffic_source": 0,
        "has_call_to_action": 1,
        "post_datetime": 0,
        "post_hour": 18,
        "day_of_week": 5,
        "likes": 8500,
        "comments": 420,
        "shares": 150,
        "saves": 300,
        "reach": 75000,
        "impressions": 92000,
        "engagement_rate": 11.8,
        "followers_gained": 125,
        "caption_length": 180,
        "hashtags_count": 12
    }
])
        inference_pipeline(service=service, input_sample=sample)
    elif config==DEPLOY_AND_PREDICT:
        deployment_pipeline()
        inference_pipeline(service=service, input_sample=sample)
    else:
        raise ValueError("Choose deploy or predict")
    

if __name__=="__main__":
    main()