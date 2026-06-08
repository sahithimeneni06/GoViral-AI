from zenml import pipeline

from steps.clean_step import clean_data
from steps.ingest_step import ingest_data
from steps.feature_step import feature_eng
from steps.train_step import train_model
from steps.evaluate_step import evaluation
from steps.posting_time import posting_time_analysis

from zenml import Model


goviral_model = Model(name="goviral_classifier")

@pipeline(model=goviral_model)
def training_pipe():

    df = ingest_data(
        data_path="data/raw/Instagram_Analytics.csv"
    )

    clean_df = clean_data(df)

    feature_df = feature_eng(clean_df)

    model, x_test, y_test, model_uri = train_model(
        feature_df
    )

    metrics = evaluation(
        model,
        x_test,
        y_test
    )

    posting_time_analysis(clean_df)