
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Intelligence Dashboard")
st.markdown(
    "### AI-Powered Customer Churn Prediction & Business Analytics"
)

st.caption("Data Science Portfolio Project | Machine Learning")

# ==========================================
# 2. LOAD DATASET
# ==========================================

DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "Telco-Customer-Churn.csv"
)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    required_columns = [
        "customerID",
        "Churn",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Contract"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"],
        errors="coerce"
    )

    data["MonthlyCharges"] = pd.to_numeric(
        data["MonthlyCharges"],
        errors="coerce"
    )

    data["tenure"] = pd.to_numeric(
        data["tenure"],
        errors="coerce"
    )

    data = data.dropna(subset=["Churn"])
    data = data[data["Churn"].isin(["Yes", "No"])]

    return data


try:
    df = load_data()

except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.info(
        "Check that your CSV file is inside the data folder "
        "and has the correct filename."
    )
    st.stop()


# ==========================================
# 3. SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Model Settings")

model_choice = st.sidebar.selectbox(
    "Select Machine Learning Model",
    ["Random Forest", "Logistic Regression"]
)

threshold = st.sidebar.slider(
    "Churn Probability Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

st.sidebar.info(
    "Increase the threshold to make the model "
    "more selective when identifying high-risk customers."
)


# ==========================================
# 4. DATA PREPROCESSING
# ==========================================

X = df.drop(
    columns=["customerID", "Churn"]
)

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

categorical_transformer = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_transformer,
        numeric_cols
    ),
    (
        "categorical",
        categorical_transformer,
        categorical_cols
    )
])


# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================

if model_choice == "Random Forest":

    classifier = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

else:

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )


model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


with st.spinner("Training Machine Learning Model..."):

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)


# ==========================================
# 6. BUSINESS OVERVIEW
# ==========================================

st.header("📈 Business Overview")

total_customers = len(df)

churned_customers = int(
    (df["Churn"] == "Yes").sum()
)

retained_customers = (
    total_customers - churned_customers
)

churn_rate = (
    churned_customers / total_customers
) * 100

avg_monthly_charges = df["MonthlyCharges"].mean()

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

k2.metric(
    "Churned Customers",
    f"{churned_customers:,}"
)

k3.metric(
    "Retained Customers",
    f"{retained_customers:,}"
)

k4.metric(
    "Overall Churn Rate",
    f"{churn_rate:.2f}%"
)

st.caption(
    f"Average monthly charge: ${avg_monthly_charges:.2f}"
)

st.divider()


# ==========================================
# 7. CUSTOMER ANALYTICS
# ==========================================

st.header("📊 Customer Analytics")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    fig, ax = plt.subplots()

    ax.pie(
        churn_counts,
        labels=churn_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Customer Churn Distribution")

    st.pyplot(fig)
    plt.close(fig)


with col2:

    st.subheader("Churn by Contract Type")

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    st.bar_chart(contract_data)


st.subheader("Monthly Charges vs Customer Churn")

fig, ax = plt.subplots()

df.boxplot(
    column="MonthlyCharges",
    by="Churn",
    ax=ax
)

ax.set_title("Monthly Charges by Churn Status")
ax.set_xlabel("Churn")
ax.set_ylabel("Monthly Charges")

fig.suptitle("")

st.pyplot(fig)
plt.close(fig)

st.divider()


# ==========================================
# 8. MACHINE LEARNING PERFORMANCE
# ==========================================

st.header("🤖 Machine Learning Performance")

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", f"{accuracy:.2%}")
m2.metric("Precision", f"{precision:.2%}")
m3.metric("Recall", f"{recall:.2%}")
m4.metric("F1 Score", f"{f1:.2%}")

st.caption(
    f"Model: {model_choice} | "
    f"Test records: {len(y_test):,} | "
    f"Threshold: {threshold:.2f}"
)


# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

fig, ax = plt.subplots()

ax.imshow(cm)

ax.set_xticks(
    [0, 1],
    ["Retained", "Churned"]
)

ax.set_yticks(
    [0, 1],
    ["Retained", "Churned"]
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

st.pyplot(fig)
plt.close(fig)

st.divider()


# ==========================================
# 10. FEATURE IMPORTANCE
# ==========================================

st.header("🔍 Important Churn Factors")

if model_choice == "Random Forest":

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_values = (
        model.named_steps["classifier"]
        .feature_importances_
    )

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).head(15)

    st.bar_chart(
        importance_df.set_index("Feature")
    )

else:

    st.info(
        "Feature importance chart is currently displayed "
        "for the Random Forest model. Select Random Forest "
        "in the sidebar to view it."
    )

st.divider()


# ==========================================
# 11. CUSTOMER RISK ANALYSIS
# ==========================================

st.header("🚨 Customer Risk Analysis")

risk_data = df.loc[
    X_test.index,
    ["customerID", "tenure", "MonthlyCharges"]
].copy()

risk_data["Actual Churn"] = (
    df.loc[X_test.index, "Churn"]
)

risk_data["Churn Probability"] = probabilities

risk_data["Risk Level"] = np.select(
    [
        probabilities < 0.25,
        probabilities < 0.50
    ],
    [
        "Low",
        "Medium"
    ],
    default="High"
)

risk_data["Churn Probability"] = (
    risk_data["Churn Probability"] * 100
).round(2)

risk_counts = risk_data["Risk Level"].value_counts()

r1, r2, r3 = st.columns(3)

r1.metric(
    "High Risk Customers",
    int(risk_counts.get("High", 0))
)

r2.metric(
    "Medium Risk Customers",
    int(risk_counts.get("Medium", 0))
)

r3.metric(
    "Low Risk Customers",
    int(risk_counts.get("Low", 0))
)


# ==========================================
# 12. HIGH RISK CUSTOMER TABLE
# ==========================================

st.subheader("Customers Requiring Attention")

high_risk = risk_data[
    risk_data["Risk Level"] == "High"
].sort_values(
    "Churn Probability",
    ascending=False
)

if len(high_risk) > 0:

    st.dataframe(
        high_risk.head(20),
        width="stretch"
    )

else:

    st.info(
        "No high-risk customers found in the test dataset "
        "at the current risk classification settings."
    )


# ==========================================
# 13. DATASET EXPLORER
# ==========================================

st.divider()

st.header("📁 Dataset Explorer")

st.write(
    f"Dataset contains {df.shape[0]:,} rows "
    f"and {df.shape[1]} columns."
)

st.dataframe(
    df.head(20),
    width="stretch"
)


# ==========================================
# 14. DOWNLOAD REPORT
# ==========================================

st.subheader("Download Customer Risk Report")

csv_data = risk_data.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Risk Analysis CSV",
    data=csv_data,
    file_name="customer_risk_analysis.csv",
    mime="text/csv"
)


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Intelligence | Data Science Portfolio Project"
)

st.caption(
    "Built using Python, Pandas, Scikit-learn, "
    "Matplotlib and Streamlit."
)
