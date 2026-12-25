from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_pipeline.joblib"

LOW_CUTOFF = 0.40
HIGH_CUTOFF = 0.65

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
)


@st.cache_resource
def load_model_and_explainer():
    pipeline = joblib.load(MODEL_PATH)
    preprocessor = pipeline.named_steps["preprocessor"]
    xgb_model = pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(xgb_model)
    feature_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in preprocessor.get_feature_names_out()
    ]
    return pipeline, preprocessor, explainer, feature_names


def get_risk_tier(proba: float) -> tuple[str, str]:
    if proba >= HIGH_CUTOFF:
        return "High Risk", "error"
    if proba >= LOW_CUTOFF:
        return "Medium Risk", "warning"
    return "Low Risk", "success"


def get_recommendations(customer: dict, risk_tier: str) -> list[str]:
    if risk_tier == "Low Risk":
        return [
            "No urgent discount needed—keep this customer on standard engagement.",
            "Consider inviting them to a referral or loyalty upgrade program.",
        ]

    tips = []
    if customer["Contract"] == "Month-to-month":
        tips.append(
            "Offer a **10–15% discount** or free perk to move from **Month-to-month** to a **1-year contract**."
        )
    if customer["InternetService"] == "Fiber optic" and (
        customer["OnlineSecurity"] == "No" or customer["TechSupport"] == "No"
    ):
        tips.append(
            "Bundle **Online Security** or **Tech Support** at a promotional rate for Fiber optic plans."
        )
    if customer["PaymentMethod"] == "Electronic check":
        tips.append(
            "Encourage switching from **Electronic check** to **automatic bank transfer or credit card** with a small bill credit."
        )
    if customer["tenure"] <= 12:
        tips.append(
            "Trigger an **early-lifecycle check-in call** to resolve onboarding or service friction before month 12."
        )
    if customer["MonthlyCharges"] >= 80:
        tips.append(
            "Review their package for unused add-ons to offer a right-sized plan with a lower monthly bill."
        )

    if not tips:
        tips.append(
            "Reach out with a proactive satisfaction survey and a modest loyalty credit."
        )
    return tips


if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`. Run `python src/train.py` first."
    )
    st.stop()

pipeline, preprocessor, explainer, feature_names = load_model_and_explainer()

st.title("Telco Customer Churn Prediction & Retention Tool")
st.markdown(
    "Predict individual churn risk with a tuned **XGBoost** pipeline, inspect the top **SHAP** drivers behind the score, and view targeted retention actions."
)

# --- Sidebar Customer Inputs ---
st.sidebar.header("Customer Profile")

st.sidebar.subheader("Account & Billing")
tenure = st.sidebar.slider("Tenure (months)", min_value=0, max_value=72, value=6)
contract = st.sidebar.selectbox(
    "Contract", ["Month-to-month", "One year", "Two year"]
)
monthly_charges = st.sidebar.number_input(
    "Monthly Charges ($)", min_value=15.0, max_value=150.0, value=85.0, step=1.0
)
auto_total = st.sidebar.checkbox(
    "Auto-calculate Total Charges (Tenure × Monthly)", value=True
)
if auto_total:
    total_charges = round(tenure * monthly_charges, 2)
    st.sidebar.caption(f"Estimated Total Charges: **${total_charges:,.2f}**")
else:
    total_charges = st.sidebar.number_input(
        "Total Charges ($)", min_value=0.0, max_value=10000.0, value=round(tenure * monthly_charges, 2), step=10.0
    )

paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)

st.sidebar.subheader("Services")
phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = (
    st.sidebar.selectbox("Multiple Lines", ["No", "Yes"])
    if phone_service == "Yes"
    else "No phone service"
)

internet_service = st.sidebar.selectbox(
    "Internet Service", ["Fiber optic", "DSL", "No"]
)
if internet_service == "No":
    online_security = "No internet service"
    online_backup = "No internet service"
    device_protection = "No internet service"
    tech_support = "No internet service"
    streaming_tv = "No internet service"
    streaming_movies = "No internet service"
else:
    online_security = st.sidebar.selectbox("Online Security", ["No", "Yes"])
    online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes"])
    device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes"])
    tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes"])
    streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes"])
    streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes"])

st.sidebar.subheader("Demographics")
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
senior_label = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
senior_citizen = 1 if senior_label == "Yes" else 0
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])

customer_data = {
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}
input_df = pd.DataFrame([customer_data])

# --- Prediction ---
proba = float(pipeline.predict_proba(input_df)[0, 1])
risk_tier, badge_type = get_risk_tier(proba)

# --- Main Layout ---
col1, col2 = st.columns([1, 1.3], gap="large")

with col1:
    st.subheader("Prediction Summary")
    st.metric(label="Churn Risk Score*", value=f"{proba * 100:.1f}%")
    st.progress(min(max(proba, 0.0), 1.0))

    if badge_type == "error":
        st.error(f"**{risk_tier}** (≥ {int(HIGH_CUTOFF * 100)}%) — High priority for proactive retention.")
    elif badge_type == "warning":
        st.warning(f"**{risk_tier}** ({int(LOW_CUTOFF * 100)}%–{int(HIGH_CUTOFF * 100) - 1}%) — Suitable for low-cost outreach.")
    else:
        st.success(f"**{risk_tier}** (< {int(LOW_CUTOFF * 100)}%) — Likely to stay.")

    st.caption(
        "*Note: Model uses `scale_pos_weight` for class imbalance, so this score is tuned for ranking & risk tiers rather than raw calibrated probabilities."
    )

    st.subheader("Recommended Retention Actions")
    for tip in get_recommendations(customer_data, risk_tier):
        st.markdown(f"- {tip}")

with col2:
    st.subheader("Why This Score? (Top 6 SHAP Drivers)")
    transformed = preprocessor.transform(input_df)
    shap_values = np.array(explainer.shap_values(transformed))[0]

    impact_df = pd.DataFrame({"Feature": feature_names, "Impact": shap_values})
    top_df = (
        impact_df.reindex(impact_df["Impact"].abs().sort_values(ascending=False).index)
        .head(6)
        .sort_values("Impact")
    )

    fig, ax = plt.subplots(figsize=(7, 3.8))
    colors = ["#d9534f" if val > 0 else "#2b7bba" for val in top_df["Impact"]]
    ax.barh(top_df["Feature"], top_df["Impact"], color=colors)
    ax.axvline(0, color="#555555", linewidth=0.9)
    ax.set_xlabel("SHAP Impact (Red = Pushes Risk Up, Blue = Pushes Risk Down)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with st.expander("About the Model & Thresholds"):
    st.markdown(
        """
        - **Algorithm:** XGBoost Classifier inside a Scikit-Learn `Pipeline` (`StandardScaler` + `OneHotEncoder`).
        - **Test Set Ranking Metrics:** ROC-AUC **0.8462** | PR-AUC **0.6639**.
        - **Why 40% and 65% Cutoffs?** On the test set, a `0.40` cutoff catches **84.5%** of churners (ideal for low-cost automated outreach), while `0.65` cuts false alarms in half with **60.7%** precision (ideal for expensive retention offers).
        """
    )