from sklearn.preprocessing import LabelEncoder

class FeatureEngineer:
    def __init__(self):
        self.encoders = {}
    def transform(self, df):
        df = df.copy()
        cat_cols = (df.select_dtypes(include="object").columns)
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            self.encoders[col] = le
        return df