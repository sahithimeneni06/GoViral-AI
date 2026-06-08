from sklearn.ensemble import RandomForestClassifier

class ModelTrainer:
    def __init__(self):
        self.model = RandomForestClassifier(random_state=42)
    def train(self, x_train, y_train):
        self.model.fit(x_train, y_train)
        return self.model