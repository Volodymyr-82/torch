from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import torch
import torch.nn as nn # Added for Net
import torch.optim as optim # Added for PyTorchWrapper
from sklearn.base import BaseEstimator, RegressorMixin # Added for PyTorchWrapper

from Net import Net # Keep Net import

# Inlined PyTorchWrapper class definition
class PyTorchWrapper(BaseEstimator, RegressorMixin):
    def __init__(self, in_features, epochs=500, lr=0.001):
        self.in_features = in_features
        self.epochs = epochs
        self.lr = lr
        self.model = Net(in_features)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def fit(self, X, y):
        X_t = X.float() if isinstance(X, torch.Tensor) else torch.tensor(X).float()
        y_t = y.float().reshape(-1, 1) if isinstance(y, torch.Tensor) else torch.tensor(y).float().reshape(-1, 1)

        self.model.train()
        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            outputs = self.model(X_t)
            loss = self.criterion(outputs, y_t)
            loss.backward()
            self.optimizer.step()
        self.is_fitted_ = True
        return self

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_t = X.float() if isinstance(X, torch.Tensor) else torch.tensor(X).float()
            return self.model(X_t).numpy()

from data import df

X=df.drop(['volume'], axis=1).astype('float').values
y=np.log(df['volume']).values


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
scalar=StandardScaler().set_output(transform="pandas")
X_train=scalar.fit_transform(X_train).values
X_test=scalar.transform(X_test).values
X_train = torch.tensor(X_train).float()
X_test = torch.tensor(X_test).float()

y_original_test = y_test # Зберігаємо оригінальні значення y_test (логарифмовані, але не масштабовані)

# Конвертуємо в тензори (y_train і y_test вже логарифмовані)
y_train = torch.tensor(y_train).float()
y_test = torch.tensor(y_test).float()

def create_pipeline(in_features):
    pipeline = TransformedTargetRegressor(
        regressor=PyTorchWrapper(in_features=in_features, epochs=1000), # Навчаємо мережу
        transformer=StandardScaler() # Масштабуємо y (логарифмований)
    )
    return pipeline

pipeline = create_pipeline(X.shape[1])
