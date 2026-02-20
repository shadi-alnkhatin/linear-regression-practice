import numpy as np
import matplotlib.pyplot as plt
import numpy as np

class LinearRegressionGD:

    def __init__(self, learning_rate=0.01, epochs=1000, standardize=True):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.standardize = standardize
        
        self.w = None
        self.b = None
        self.cost_history = []
        
        self.mean = None
        self.std = None

    def _standardize(self, X, training=False):
        if training:
            self.mean = np.mean(X, axis=0)
            self.std = np.std(X, axis=0)
            self.std[self.std == 0] = 1
        
        return (X - self.mean) / self.std

    def fit(self, X, y):
        n_samples, n_features = X.shape

        if self.standardize:
            X = self._standardize(X, training=True)

        np.random.seed(42)
        self.w = np.random.randn(n_features)
        self.b = np.random.randn()

        for epoch in range(self.epochs):
            y_pred = self.predict(X, already_scaled=True)
            error = y_pred - y

            grad_w = (X.T @ error) / n_samples
            grad_b = np.mean(error)

            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b

            cost = 0.5 * np.mean(error ** 2)
            self.cost_history.append(cost)

            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:4d}: Cost = {cost:.4f}")

    def predict(self, X, already_scaled=False):
        if self.standardize and not already_scaled:
            X = self._standardize(X, training=False)

        return X @ self.w + self.b
    