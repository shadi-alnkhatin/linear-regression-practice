from sklearn.datasets import fetch_california_housing
from linearRegressionGD import LinearRegressionGD

california = fetch_california_housing()
X = california.data[:, 0]  # MedInc
y = california.target

model = LinearRegressionGD(learning_rate=0.01, epochs=1000)
model.fit(X, y)
model.plot_fit(X, y)