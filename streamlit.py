import streamlit as st
import pandas as pd
import joblib

st.title("Boston House Price Prediction")
st.caption("Built with Streamlit + XGBoost")

model = joblib.load("xgboost_boston.pkl")

st.header("House information")

crim = st.number_input("Crime Rate (CRIM)", min_value=0.0, value=0.1)
zn = st.number_input("Residential Land Zoned (%) (ZN)", min_value=0.0, value=5.0)
indus = st.number_input("Non-retail Business Acres (INDUS)", min_value=0.0, value=5.0)
chas = st.selectbox("Borders Charles River (CHAS)", [0, 1])
nox = st.number_input("Nitric Oxides Concentration (NOX)", min_value=0.0, value=0.5)
rm = st.number_input("Average Number of Rooms (RM)", min_value=1.0, value=6.0)
age = st.number_input("Houses Built before 1940 (%) (AGE)", min_value=0.0, value=50.0)
dis = st.number_input("Distance to Employment Center (DIS)", min_value=0.0, value=4.0)
rad = st.selectbox("Highway Accessibility (RAD)", list(range(1, 25)))
tax = st.number_input("Property Tax Rate (TAX)", min_value=0.0, value=300.0)
ptratio = st.number_input("Pupil-Teacher Ratio (PRATIO)", min_value=0.0, value=18.0)
black = st.number_input("Town Demographic Index (Black)", min_value=0.0, value=380.0)
lstat = st.number_input("Lower Status Population (%) (LSTAT)", min_value = 0.0, value=12.0)


#Homework:
# Create a dataframe using pd.DataFrame
#You can look at the streamlit script for Titanic Predictoin
#to see how we did.
#Examples of the features:
#"crim": crim,
#"zn: zn,

input_data = pd.DataFrame([{
    "rad":rad,
    "chas":chas,
    "rm":rm,
    "crim":crim,
    "indus":indus,
    "tax":tax,
    "age":age,
    "zn":zn,
    "nox":nox,
    "dis":dis,
    "ptratio":ptratio,
    "black":black,
    "lstat":lstat
}])

if st.button("Predict House Price"):
    prediction = model.predict(input_data)[0]

    st.success(f"Predicted House Price: ${prediction * 1000:,.2f}")

