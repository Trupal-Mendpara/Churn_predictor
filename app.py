import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load('churn_model.pkl')

pipeline = load_model()

st.title("🏦 Bank Customer Churn Predictor")
st.write("Enter the customer's details below to predict the likelihood of them leaving the bank.")

with st.form("churn_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=35)
        tenure = st.slider("Tenure (Years)", 0, 10, 5)
        
    with col2:
        balance = st.number_input("Balance ($)", min_value=0.0, value=50000.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_credit_card = st.radio("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        is_active = st.radio("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=100000.0)

    submit = st.form_submit_button("Predict Churn Risk")

if submit:
    
    input_dict = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_credit_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary
    }
  
    input_df = pd.DataFrame([input_dict])

    churn_prediction = pipeline.predict(input_df)[0]
    churn_probability = pipeline.predict_proba(input_df)[:, 1][0]
    
    st.divider()
    if churn_prediction == 1:
        st.error(f"### High Risk: Customer is likely to Churn")
    else:
        st.success(f"### Low Risk: Customer is likely to Stay")
        
    st.write(f"**Churn Probability:** {churn_probability:.2%}")
    st.progress(churn_probability)