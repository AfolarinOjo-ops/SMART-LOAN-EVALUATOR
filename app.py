#libraries essential for the front-end
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

#page title and layout 
st.set_page_config(page_title="Smart loan Evaluator", layout="wide")

#main heading
st.title("Credit Risk Asessment Engine")
st.markdown("Adjust the applicant's profile to predict their likelihood of default.")

#store model to memory to prevent it from  reloading the heavy file every time the slider is moved
@st.cache_resource
def load_model():
    return joblib.load("credit_model.pkl") #loads the file
model = load_model() #executes the function above to load the model into a variable called model

# 3. Initialize Session State (Defaults for Inputs and Evaluation Status)
if "loan_amnt" not in st.session_state:
    st.session_state.loan_amnt = 15000
if "int_rate" not in st.session_state:
    st.session_state.int_rate = 12.5
if "annual_inc" not in st.session_state:
    st.session_state.annual_inc = 75000
if "dti" not in st.session_state:
    st.session_state.dti = 18.0
if "evaluated" not in st.session_state:
    st.session_state.evaluated = False

#interactive inputs 
st.sidebar.header("Applicant Profile")
loan_amnt = st.sidebar.number_input("Loan Amount (NGN)", min_value=1000, max_value=40000, value=st.session_state.loan_amnt)
int_rate = st.sidebar.slider("Interest Rate (%)", min_value=5.0, max_value=30.0, value=st.session_state.int_rate)
annual_inc = st.sidebar.number_input("Annual Income (NGN)", min_value=10000, max_value=500000, value=st.session_state.annual_inc)
dti = st.sidebar.slider("Debt-to-Income Ratio (%)",min_value=0.0, max_value=50.0, value=st.session_state.dti)

#Action Buttons Side-by-Side in the Sidebar
col_btn1, col_btn2 = st.sidebar.columns(2)
get_result_btn = col_btn1.button("Get Result")
reset_btn = col_btn2.button("Reset")

# Handle Reset Logic
if reset_btn:
    st.session_state.loan_amnt = 15000
    st.session_state.int_rate = 12.5
    st.session_state.annual_inc = 75000
    st.session_state.dti = 18.0
    st.session_state.evaluated = False
    st.rerun()

# Handle Get Result Logic
if get_result_btn:
    st.session_state.evaluated = True

# Main Dashboard Layout & Results Display
col1, col2 = st.columns(2)

if st.session_state.evaluated:
    # Package input data for the model
    input_data = pd.DataFrame(
        [[loan_amnt, int_rate, annual_inc, dti]],
        columns=["loan_amnt", "int_rate", "annual_inc", "dti"],
    )

    # Make Prediction
    default_prob = model.predict_proba(input_data)[0][1]

    with col1:
        st.subheader("Underwriting Decision")
        st.metric("Probability of Default", f"{default_prob * 100:.2f}%")

        if default_prob < 0.20:
            st.success("Decision: Approved (Low Risk)")
        elif default_prob < 0.35:
            st.warning("Decision: Manual Review Required (Medium Risk)")
        else:
            st.error("Decision: Rejected (High Risk)")

    with col2:
        st.subheader("What drove this decision?")
        importance = pd.DataFrame({
            "Feature": input_data.columns, 
            "Impact": model.feature_importances_
        }).sort_values("Impact", ascending=True)

        fig = px.bar(importance, x="Impact", y="Feature", orientation="h")
        st.plotly_chart(fig, use_container_width=True)

else:
    with col1:
        st.info("👈 Configure the applicant's details on the sidebar and click **Get Result** to see the evaluation.")