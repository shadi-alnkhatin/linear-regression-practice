import numpy as np
import matplotlib.pyplot as plt

class LinearRegressionGD:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = None
        self.b = None
        self.cost_history = []

    def fit(self, X, y):
        np.random.seed(42)
        self.w = np.random.rand()
        self.b = np.random.rand()

        n = len(X)

        # Gradient Descent
        for epoch in range(self.epochs):
            y_pred = self.predict(X)
            error = y_pred - y
            grad_w = np.mean(error * X)
            grad_b = np.mean(error)
            
            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b

            cost = 0.5 * np.mean(error**2)
            self.cost_history.append(cost)

            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:4d}: Cost = {cost:.4f}, w = {self.w:.4f}, b = {self.b:.4f}")

    def predict(self, X):
        return self.w * X + self.b

    def plot_fit(self, X, y, sample_size=2000):
        n = len(X)
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        ax1 = axes[0]
        indices = np.random.choice(n, sample_size, replace=False)
        ax1.scatter(X[indices], y[indices], alpha=0.3, s=10, c='cyan', label='Actual Data')
        x_line = np.linspace(X.min(), X.max(), 100)
        y_line = self.predict(x_line)
        ax1.plot(x_line, y_line, 'r-', linewidth=3, label=f'Fitted Line: y = {self.w:.2f}x + {self.b:.2f}')
        ax1.set_xlabel('Median Income (MedInc)', fontsize=12)
        ax1.set_ylabel('House Price ($100k)', fontsize=12)
        ax1.set_title('Linear Regression: Income vs Price', fontsize=14)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        # Cost convergence
        ax2 = axes[1]
        ax2.plot(self.cost_history, 'lime', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Cost (MSE)', fontsize=12)
        ax2.set_title('Training Cost vs Epochs', fontsize=14)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()