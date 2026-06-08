from zenml import step
from src.data_cleaning import DataCleaner

@step
def clean_data(df):
    cleaner = DataCleaner()
    clean_df = cleaner.clean_data(df)
    return clean_df