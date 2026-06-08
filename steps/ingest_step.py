from zenml import step
import pandas as pd

@step
def ingest_data(data_path:str)->pd.DataFrame:
    df = pd.read_csv(data_path)
    return df