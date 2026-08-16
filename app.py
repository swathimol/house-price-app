import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

@st.cache_resource
def load_model():
    bundle = joblib.load("model.pkl")
    return bundle["model"], bundle["features"]

model, FEATURES = load_model()

st.title("🏠 House Price Predictor")
st.write(
    "Enter a few details about a house and get an estimated sale price. "
    "Model trained on housing data with features similar to the Kaggle "
    "*House Prices - Advanced Regression Techniques* dataset."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    gr_liv_area = st.slider("Living area (sq ft)", 400, 4500, 1500, step=50)
    overall_qual = st.slider("Overall quality (1 = poor, 10 = excellent)", 1, 10, 6)
    year_built = st.slider("Year built", 1900, 2023, 2000)
    total_bsmt_sf = st.slider("Basement area (sq ft)", 0, 3000, 800, step=50)

with col2:
    full_bath = st.selectbox("Full bathrooms", [1, 2, 3, 4], index=1)
    bedroom = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    garage_cars = st.selectbox("Garage capacity (cars)", [0, 1, 2, 3, 4], index=2)

st.divider()

if st.button("Predict price", type="primary"):
    input_df = pd.DataFrame([{
        "GrLivArea": gr_liv_area,
        "OverallQual": overall_qual,
        "YearBuilt": year_built,
        "TotalBsmtSF": total_bsmt_sf,
        "FullBath": full_bath,
        "BedroomAbvGr": bedroom,
        "GarageCars": garage_cars,
    }])[FEATURES]

    prediction = model.predict(input_df)[0]

    st.success(f"### Estimated sale price: ${prediction:,.0f}")

    with st.expander("See the inputs used for this prediction"):
        st.dataframe(input_df, hide_index=True)

st.divider()
st.caption(
    "⚠️ This model is trained on synthetic/demo data for teaching purposes. "
    "Predictions are illustrative, not real market valuations."
)
