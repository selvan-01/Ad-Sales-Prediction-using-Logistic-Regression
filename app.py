"""
===========================================
🚀 AdConvert AI - Streamlit Web App
Predict if a customer will buy based on
Age & Salary using Logistic Regression
===========================================
"""

# ==============================
# 📦 Import Libraries
# ==============================

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ==============================
# 🎯 Page Configuration
# ==============================

st.set_page_config(page_title="AdConvert AI", layout="centered")

st.title("📊 AdConvert AI")
st.subheader("Predict Customer Purchase Behavior")

# ==============================
# 📂 Load Dataset
# ==============================

@st.cache_data
def load_data():
    data = pd.read_csv("DigitalAd_dataset.csv")
    return data

dataset = load_data()

# ==============================
# 🔍 Show Dataset (Optional)
# ==============================

if st.checkbox("Show Dataset"):
    st.write(dataset)

# ==============================
# 🎯 Prepare Data
# ==============================

X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# ==============================
# 🤖 Train Model
# ==============================

model = LogisticRegression()
model.fit(X_train, y_train)

# ==============================
# 🎛 User Input UI
# ==============================

st.markdown("### 👤 Enter Customer Details")

age = st.slider("Customer Age", 18, 60, 25)
salary = st.slider("Customer Salary", 10000, 150000, 50000)

# ==============================
# 🔮 Prediction Button
# ==============================

if st.button("Predict"):

    input_data = np.array([[age, salary]])
    input_scaled = sc.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("✅ Customer is likely to BUY the product")
    else:
        st.error("❌ Customer is NOT likely to buy")

# ==============================
# 📊 Model Accuracy
# ==============================

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.markdown("### 📈 Model Performance")
st.write(f"Accuracy: **{accuracy * 100:.2f}%**")

# ==============================
# 🎉 Footer
# ==============================

st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Machine Learning")