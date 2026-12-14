# Lab Task: Train and evaluate a Decision Tree Classifier for fruit classification.
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix

# Fictional fruit records for classroom practice.
df = pd.DataFrame({
    "sweetness": [2, 3, 3, 4, 4, 5, 3, 4, 6, 7, 7, 8,
                  8, 9, 6, 7, 5, 6, 7, 8, 8, 9, 7, 6],
    "sourness": [9, 8, 7, 8, 7, 6, 9, 6, 3, 2, 3, 2,
                 1, 1, 4, 3, 4, 3, 2, 3, 2, 1, 4, 2],
    "weight_g": [85, 90, 100, 110, 95, 105, 115, 120,
                 140, 150, 155, 160, 170, 180, 135, 145,
                 170, 190, 200, 210, 220, 230, 195, 185],
    "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8
})

features = ["sweetness", "sourness", "weight_g"]
X = df[features]
y = df["fruit"]

# 75% training data, 25% testing data.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print("Training:", X_train.shape)
print("Testing:", X_test.shape)

# Train the tree using only the training set.
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

# Evaluate on unseen records.
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100
print("Actual:", y_test.tolist())
print("Predicted:", y_pred.tolist())
print(f"Accuracy: {accuracy:.2f}%")

labels = ["Apple", "Lemon", "Orange"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
print("Confusion Matrix (rows = actual, columns = predicted)")
print("Class order:", labels)
print(cm)

# Display the learned decision rules.
print(export_text(model, feature_names=features))

# Save the model and its test accuracy together.
os.makedirs("model", exist_ok=True)
joblib.dump({"model": model, "accuracy": accuracy}, "model/model.joblib")
print("Model saved as model/model.joblib")
