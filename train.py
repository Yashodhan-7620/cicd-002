import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier


# Load dataset
data = pd.read_csv("./data/student_placement.csv")

# Separate features and target
X = data.drop("Placement", axis=1)
y = data["Placement"]

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully.")
print("Model saved as model.pkl")