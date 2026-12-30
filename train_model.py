"""Train and save an Iris classification model."""
from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "iris_model.joblib"

iris = load_iris(as_frame=True)
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", DecisionTreeClassifier(max_depth=3, random_state=42))
])
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

artifact = {
    "model": model,
    "feature_names": list(X.columns),
    "target_names": list(iris.target_names),
    "feature_ranges": {
        name: [float(X[name].min()), float(X[name].max())]
        for name in X.columns
    },
    "accuracy": float(accuracy),
}
joblib.dump(artifact, MODEL_PATH)

print(f"Model saved to: {MODEL_PATH}")
print(f"Test accuracy: {accuracy:.3f}")
print(classification_report(y_test, predictions, target_names=iris.target_names))
