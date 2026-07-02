import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

model = joblib.load("models/house_price_model.pkl")

st.title("🏠 House Price Prediction")


st.markdown(
    "<h5 style='color:gray;'>Developed by Aayush Patidar</h5>",
    unsafe_allow_html=True
)
st.sidebar.header("House Details")

bedrooms = st.sidebar.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=20,
    value=3
)

bathrooms = st.sidebar.number_input(
    "Number of Bathrooms",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.5
)

living_area = st.sidebar.number_input(
    "Living Area (sq ft)",
    min_value=300,
    value=2000
)

grade = st.sidebar.slider(
    "Grade of House",
    1,
    13,
    7
)

lot_area = st.sidebar.number_input("Lot Area", min_value=100, value=5000)

floors = st.sidebar.number_input("Number of Floors", min_value=1.0, max_value=5.0, value=1.0, step=0.5)

waterfront = st.sidebar.selectbox(
    "Waterfront Present",
    [0, 1]
)

views = st.sidebar.slider(
    "Number of Views",
    0,
    4,
    0
)

condition = st.sidebar.slider(
    "Condition of House",
    1,
    5,
    3
)

house_area = st.sidebar.number_input(
    "Area excluding Basement",
    min_value=300,
    value=1800
)

basement = st.sidebar.number_input(
    "Basement Area",
    min_value=0,
    value=0
)

built_year = st.sidebar.number_input(
    "Built Year",
    min_value=1900,
    max_value=2025,
    value=2000
)

renovation = st.sidebar.number_input(
    "Renovation Year",
    min_value=0,
    max_value=2025,
    value=0
)

postal = st.sidebar.number_input(
    "Postal Code",
    value=122001
)

latitude = st.sidebar.number_input(
    "Latitude",
    value=52.80,
    format="%.4f"
)

longitude = st.sidebar.number_input(
    "Longitude",
    value=-114.40,
    format="%.4f"
)

living_renov = st.sidebar.number_input(
    "Living Area Renov",
    value=2000
)

lot_renov = st.sidebar.number_input(
    "Lot Area Renov",
    value=5000
)

schools = st.sidebar.selectbox(
    "Schools Nearby",
    [1,2,3]
)

airport = st.sidebar.slider(
    "Distance from Airport",
    50,
    80,
    60
)

month = st.sidebar.slider(
    "Month",
    1,
    12,
    6
)

day = st.sidebar.slider(
    "Day",
    1,
    31,
    15
)

predict = st.sidebar.button("Predict Price")

if predict:

    input_data = pd.DataFrame({
        "number of bedrooms":[bedrooms],
        "number of bathrooms":[bathrooms],
        "living area":[living_area],
        "lot area":[lot_area],
        "number of floors":[floors],
        "waterfront present":[waterfront],
        "number of views":[views],
        "condition of the house":[condition],
        "grade of the house":[grade],
        "Area of the house(excluding basement)":[house_area],
        "Area of the basement":[basement],
        "Built Year":[built_year],
        "Renovation Year":[renovation],
        "Postal Code":[postal],
        "Lattitude":[latitude],
        "Longitude":[longitude],
        "living_area_renov":[living_renov],
        "lot_area_renov":[lot_renov],
        "Number of schools nearby":[schools],
        "Distance from the airport":[airport],
        "Month":[month],
        "Day":[day]
    })

    prediction = model.predict(input_data)

    st.success(f"🏠 Predicted House Price: ₹ {prediction[0]:,.0f}")

st.write(
    "Predict house prices using a Machine Learning Random Forest model."
)