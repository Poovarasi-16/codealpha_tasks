import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Credit Risk Prediction System")
st.write("Predict whether a customer may default on a loan.")

st.success("Credit Risk Prediction App Started!")
df = pd.read_csv("credit_risk_dataset.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)
st.subheader("Data Information")

st.write("Missing Values:")
st.write(df.isnull().sum())

st.write("Duplicate Rows:")
st.write(df.duplicated().sum())

st.subheader("Statistical Summary")
st.write(df.describe())
st.subheader("Data Cleaning")

df = df.drop_duplicates()

for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())

st.success("Data Cleaning Completed!")

st.write("Cleaned Dataset Shape:", df.shape)
st.write("Remaining Missing Values:")
st.write(df.isnull().sum())
# Feature Engineering
st.subheader("Feature Engineering")

if "loan_amnt" in df.columns and "loan_int_rate" in df.columns:
    df["estimated_annual_interest"] = (
        df["loan_amnt"] * df["loan_int_rate"] / 100
    )

st.success("Feature Engineering Completed!")
st.dataframe(df.head())
from sklearn.model_selection import train_test_split
# Feature Encoding

st.subheader("Feature Encoding")

# Separate input and target
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# Convert categorical data into numerical data
X = pd.get_dummies(X, drop_first=True)

st.success("Feature Encoding Completed!")

st.write("Encoded Dataset:")
st.dataframe(X.head())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

st.subheader("Train Test Split")

st.write("Training Data Shape:", X_train.shape)
st.write("Testing Data Shape:", X_test.shape)

st.success("Train Test Split Completed!")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

st.subheader("Random Forest Model Training")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)

st.write("ROC-AUC Score:", round(roc_auc, 4))

accuracy = accuracy_score(y_test, y_pred)

st.write("Model Accuracy:", round(accuracy * 100, 2), "%")

st.write("Classification Report:")
st.text(classification_report(y_test, y_pred))

st.success("Model Training Completed!")
st.subheader("Confusion Matrix")

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)
# Credit Risk Prediction

st.header("Credit Risk Prediction")

st.write("Enter Customer Details to Predict Loan Default")

input_data = {}
for col in df.drop("loan_status", axis=1).columns:

    if not pd.api.types.is_numeric_dtype(df[col]):

        options = sorted(df[col].dropna().astype(str).unique().tolist())

        if options:
            input_data[col] = st.selectbox(
                col,
                options
            )
        else:
            input_data[col] = "Unknown"
            st.warning(f"No options available for {col}")

    else:
        median_value = pd.to_numeric(
            df[col], errors="coerce"
        ).median()

        input_data[col] = st.number_input(
            col,
            value=float(median_value)
        )

if st.button("Predict Credit Risk"):

    input_df = pd.DataFrame([input_data])

    input_encoded = pd.get_dummies(input_df)

    input_encoded = input_encoded.reindex(
        columns=X.columns,
        fill_value=0
    )

    prediction = model.predict(input_encoded)

    if prediction[0] == 1:
        st.error("Loan Default Risk")
    else:
        st.success("No Loan Default Risk")



