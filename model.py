from sklearn.datasets import fetch_california_housing
from linearRegressionGD import LinearRegressionGD

california = fetch_california_housing()
X = california.data
y = california.target

model = LinearRegressionGD(learning_rate=0.01, epochs=1000, standardize=True)
model.fit(X, y)

predictions = model.predict(X)
print(predictions)