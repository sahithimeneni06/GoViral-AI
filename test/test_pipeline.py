import pandas as pd
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_cleaning import DataCleaner
from src.feature_engineering import FeatureEngineer
from src.model_evaluator import ModelEvaluator
from src.model_trainer import ModelTrainer
from src.posting_time_analyzer import PostingTimeAnalyzer
from sklearn.model_selection import train_test_split

df = pd.read_csv("../data/raw/Instagram_Analytics.csv")
cleaner = DataCleaner()
df = cleaner.clean_data(df)
feat = FeatureEngineer()
df = feat.transform(df)
trainer = ModelTrainer()
x = df.drop("performance_bucket_label",axis=1)
y = df["performance_bucket_label"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = trainer.train(x_train, y_train)
evaluator = ModelEvaluator()
metrics = evaluator.evaluate(model, x_test, y_test)
print(metrics)
post = PostingTimeAnalyzer(feat.encoders)
technology = (
    feat.encoders["content_category"]
    .transform(["Technology"])[0]
)

reel = (
    feat.encoders["media_type"]
    .transform(["reel"])[0]
)

recommendation = (
    post.recommend_posting_time(
        df,
        content_category=technology,
        media_type=reel
    )
)

print(recommendation)