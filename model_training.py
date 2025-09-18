import joblib
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
iris = load_iris()
X, y = iris.data, iris.target

# Preprocess features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_scaled, y)

# Save model and scaler
joblib.dump(model, "iris_model.joblib", compress=3)
joblib.dump(scaler, "scaler.joblib", compress=3)

print("Model and scaler saved successfully!")
