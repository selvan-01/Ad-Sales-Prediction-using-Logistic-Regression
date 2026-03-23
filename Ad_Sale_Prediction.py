"""
===========================================
📊 Ad Sale Prediction using Machine Learning
Model: Logistic Regression
===========================================
"""

# ==============================
# 📦 Import Required Libraries
# ==============================

import pandas as pd              # For handling dataset
import numpy as np               # For numerical operations

# ==============================
# 📂 Upload Dataset (Google Colab)
# ==============================

from google.colab import files
uploaded = files.upload()

# ==============================
# 📊 Load Dataset
# ==============================

dataset = pd.read_csv("DigitalAd_dataset.csv")

# ==============================
# 🔍 Dataset Overview
# ==============================

print("Dataset Shape:", dataset.shape)   # Rows & Columns
print("\nFirst 5 Rows:\n", dataset.head())

# ==============================
# 🎯 Split Features (X) and Target (Y)
# ==============================

# X = Independent variables (Age, Salary)
X = dataset.iloc[:, :-1].values

# Y = Dependent variable (Purchased: 0 or 1)
Y = dataset.iloc[:, -1].values

# ==============================
# ✂ Split Data into Training & Testing
# ==============================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

# ==============================
# ⚖ Feature Scaling
# ==============================
# Scaling ensures all features contribute equally

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

# Fit on training data & transform
X_train = sc.fit_transform(X_train)

# Only transform test data (no fitting)
X_test = sc.transform(X_test)

# ==============================
# 🤖 Train the Model
# ==============================

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(random_state=0)
model.fit(X_train, y_train)

# ==============================
# 👤 Predict for New Customer
# ==============================

print("\n=== New Customer Prediction ===")

age = int(input("Enter Customer Age: "))
salary = int(input("Enter Customer Salary: "))

# Create input in required format
new_customer = [[age, salary]]

# Apply same scaling
new_customer_scaled = sc.transform(new_customer)

# Predict
result = model.predict(new_customer_scaled)

# Output result
if result[0] == 1:
    print("✅ Customer WILL BUY the product")
else:
    print("❌ Customer will NOT BUY the product")

# ==============================
# 📈 Predict Test Data
# ==============================

y_pred = model.predict(X_test)

print("\n=== Predictions vs Actual ===")
print(np.concatenate((y_pred.reshape(len(y_pred), 1),
                      y_test.reshape(len(y_test), 1)), axis=1))

# ==============================
# 📊 Model Evaluation
# ==============================

from sklearn.metrics import confusion_matrix, accuracy_score

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")