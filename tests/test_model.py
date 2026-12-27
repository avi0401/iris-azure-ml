"""Check that the saved model loads, predicts and is accurate enough."""
import mlflow.pyfunc
import pandas as pd
from sklearn.datasets import load_iris

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
MIN_ACCURACY = 0.90

iris = load_iris()
X = pd.DataFrame(iris.data, columns=FEATURES)
expected = iris.target_names[iris.target]

predictions = mlflow.pyfunc.load_model("outputs/model").predict(X)
accuracy = (predictions == expected).mean()

assert set(predictions) <= set(iris.target_names), "unknown species"
assert accuracy >= MIN_ACCURACY, f"accuracy too low: {accuracy:.4f}"
print(f"Model test passed, accuracy on all 150 flowers = {accuracy:.4f}")
