"""Customer Churn Prediction: a simple Streamlit web app."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "churn_model.joblib"

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")


@st.cache_resource
def load_package():
    """Load the saved model once and reuse it."""
    return joblib.load(MODEL_PATH)


package = load_package()

st.title("Customer Churn Prediction")
st.write("Enter a customer's details to see whether they are likely to leave or stay.")

# ---------- Customer details ----------
st.subheader("Customer")
left, right = st.columns(2)
gender = left.selectbox("Gender", ["Female", "Male"])
senior = right.selectbox("Senior citizen", ["No", "Yes"])
partner = left.selectbox("Has a partner", ["No", "Yes"])
dependents = right.selectbox("Has dependents", ["No", "Yes"])

# ---------- Services ----------
st.subheader("Services")
left, right = st.columns(2)
phone = left.selectbox("Phone service", ["Yes", "No"])
internet = right.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

# These questions only make sense if the customer has the main service
if phone == "Yes":
    multiple_lines = left.selectbox("Multiple lines", ["No", "Yes"])
else:
    multiple_lines = "No phone service"

addon_labels = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}
if internet == "No":
    addons = {name: "No internet service" for name in addon_labels}
else:
    chosen = st.multiselect("Internet add-ons", list(addon_labels.values()))
    addons = {
        name: "Yes" if label in chosen else "No"
        for name, label in addon_labels.items()
    }

# ---------- Account ----------
st.subheader("Account")
left, right = st.columns(2)
contract = left.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment = right.selectbox(
    "Payment method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
tenure = left.slider("Tenure (months)", 0, 72, 3)
monthly_charges = right.slider("Monthly charges", 18.0, 120.0, 70.0, step=0.5)
paperless = left.selectbox("Paperless billing", ["Yes", "No"])
total_charges = tenure * monthly_charges
right.metric("Estimated total charges", f"{total_charges:,.2f}")

# ---------- Prediction ----------
if st.button("Predict", type="primary"):
    customer = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        **addons,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    customer_table = pd.DataFrame([customer])[package["feature_names"]]
    risk_score = float(package["model"].predict_proba(customer_table)[0, 1])

    st.subheader("Result")
    if risk_score > package["threshold"]:
        st.error("Likely to CHURN", icon="⚠️")
    else:
        st.success("Likely to STAY", icon="✅")
    st.metric("Risk score", f"{risk_score * 100:.1f} / 100")
    st.progress(risk_score)
    st.caption(
        "The risk score ranks customers; it is not an exact probability. "
        "In testing, about half of the customers flagged as likely to churn actually stayed."
    )

st.divider()
st.caption(
    "Learning project trained on IBM's Telco Customer Churn sample dataset, which describes "
    "a fictional company. Not for decisions about real customers."
)
