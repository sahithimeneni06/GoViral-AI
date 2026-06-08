from zenml import step
from src.feature_engineering import FeatureEngineer

@step
def feature_eng(df):
    eng = FeatureEngineer()
    feature_df = eng.transform(df)
    return feature_df