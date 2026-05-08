# Heart Failure Prediction using Logistic Regression

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler


# =========================
# STEP 1: Load Dataset
# =========================
df = pd.read_csv("heart.csv")   # ensure correct file name

print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())


# =========================
# STEP 2: Features & Target
# =========================
# Most heart datasets use 'DEATH_EVENT' as target
target_column = "DEATH_EVENT"

X = df.drop(target_column, axis=1)
y = df[target_column]


# =========================
# STEP 3: Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# STEP 4: Feature Scaling
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================
# STEP 5: Train Model
# =========================
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# =========================
# STEP 6: Predictions
# =========================
y_pred = model.predict(X_test)


# =========================
# STEP 7: Evaluation Metrics
# =========================
print("\n===== MODEL PERFORMANCE =====")

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# =========================
# STEP 8: Sample Prediction
# =========================
sample = [X.iloc[0].values]

sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)

print("\nSample Prediction:", prediction)
