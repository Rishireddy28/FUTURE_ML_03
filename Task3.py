# Task3_text_classification.py
# FUTURE_ML_02 - Task 3
# Text classification with automatic CSV detection

import os
import subprocess
import sys

# -----------------------------
# 1. Install required packages if missing
# -----------------------------
def install(package):
    try:
        __import__(package)
    except ImportError:
        print(f"{package} not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

packages = ["pandas", "scikit-learn", "matplotlib", "seaborn"]
for pkg in packages:
    install(pkg)

# -----------------------------
# 2. Import packages
# -----------------------------
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# 3. Find CSV file
# -----------------------------
csv_files = [f for f in os.listdir() if f.endswith(".csv")]
if not csv_files:
    raise FileNotFoundError("No CSV file found in this folder!")
dataset_file = csv_files[0]
print(f"Using dataset: {dataset_file}")

# -----------------------------
# 4. Load dataset
# -----------------------------
data = pd.read_csv(dataset_file)
print("Dataset head:\n", data.head())

# -----------------------------
# 5. Fill missing text (if any)
# -----------------------------
for col in data.columns:
    if data[col].dtype == "object":
        data[col] = data[col].fillna("")

# -----------------------------
# 6. Features and target
# -----------------------------
X = data['text']
y = data['label']

# -----------------------------
# 7. Convert text to numeric features
# -----------------------------
vectorizer = CountVectorizer()
X_features = vectorizer.fit_transform(X)

# -----------------------------
# 8. Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=0.2, random_state=42)

# -----------------------------
# 9. Train classifier
# -----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# -----------------------------
# 10. Evaluate
# -----------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# 11. Confusion matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()