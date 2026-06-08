import pandas as pd

class DataCleaner:
    def __init__(self):
        pass
    def clean_data(self, df: pd.DataFrame)->pd.DataFrame:
        df = df.copy()
        drop_cols = ['account_id', 'post_date', 'post_id']
        existing_cols = [col for col in drop_cols if col in df.columns]
        df.drop(columns=existing_cols, inplace=True)
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        return df
    