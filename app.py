import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

bg_image_base64 = get_base64_image("plots/background.jpeg")

# ---- Load model and feature list ----
model = joblib.load("car_price_model.pkl")
feature_columns = joblib.load("model_features.pkl")
brand_model_map = joblib.load("brand_model_map.pkl")
model_target_encoding = joblib.load("model_target_encoding.pkl")
global_avg_log_price = sum(model_target_encoding.values()) / len(model_target_encoding)

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

# ---- Background styling (blurred car image + dark overlay for readability) ----
page_bg = f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url("data:image/jpg;base64,{bg_image_base64}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}
[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(10, 10, 20, 0.75);
    backdrop-filter: blur(6px);
    z-index: 0;
}}
.block-container {{
    position: relative;
    z-index: 1;
    background: rgba(20, 20, 30, 0.55);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-top: 2rem;
}}
h1, h2, h3, p, label, .stMarkdown {{ color: #f0f0f0 !important; }}

.home-card {{
    background: rgba(30, 30, 45, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 20px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    min-height: 220px;
}}
.home-card h2 {{
    font-size: 1.8rem;
    margin-bottom: 0.5rem;
}}
.home-card p {{
    font-size: 1.05rem;
    color: #d0d0d0 !important;
    margin-bottom: 1.5rem;
}}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# ---- List of brands the model was trained on ----
brands = ['Maruti', 'Hyundai', 'Mahindra', 'Tata', 'Honda', 'Ford', 'Toyota',
          'Chevrolet', 'Renault', 'Volkswagen', 'Skoda', 'Nissan', 'Audi', 'BMW',
          'Datsun', 'Fiat', 'Mercedes-Benz', 'Jaguar', 'Mitsubishi', 'Land Rover',
          'Volvo', 'Ambassador', 'Jeep', 'MG', 'OpelCorsa', 'Daewoo', 'Force',
          'Isuzu', 'Kia']


# ---- This function takes car details and returns the model's predicted price ----
# We only write this ONCE and reuse it in both Sell and Buy pages
def predict_price(brand, car_model, car_age, km_driven, fuel, seller_type, transmission, owner):
    input_dict = {col: 0 for col in feature_columns}
    input_dict['km_driven'] = km_driven
    input_dict['car_age'] = car_age

    # NEW: look up this model's target-encoded value; fallback to global average if unseen
    input_dict['model_target_enc'] = model_target_encoding.get(car_model, global_avg_log_price)

    if fuel != "CNG":
        input_dict[f"fuel_{fuel}"] = 1
    if seller_type != "Dealer":
        input_dict[f"seller_type_{seller_type}"] = 1
    if transmission == "Manual":
        input_dict['transmission_Manual'] = 1
    if owner != "First Owner":
        input_dict[f"owner_{owner}"] = 1
    input_dict[f"brand_{brand}"] = 1

    input_df = pd.DataFrame([input_dict])[feature_columns]
    predicted_log_price = model.predict(input_df)[0]
    return np.exp(predicted_log_price)


# ---- This function draws the same input form, used by both Sell and Buy pages ----
def car_details_form(key_prefix):
    brand = st.selectbox("Brand", sorted(brands), key=f"{key_prefix}_brand")
    
    # NEW: cascading model dropdown based on selected brand
    available_models = brand_model_map.get(brand, [])
    car_model = st.selectbox("Model", available_models, key=f"{key_prefix}_model")
    
    car_age = st.slider("Car Age (years)", 0, 30, 5, key=f"{key_prefix}_age")
    km_driven = st.number_input("KM Driven", min_value=0, max_value=800000, value=50000, step=1000, key=f"{key_prefix}_km")
    fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"], key=f"{key_prefix}_fuel")
    seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"], key=f"{key_prefix}_seller")
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"], key=f"{key_prefix}_trans")
    owner = st.selectbox("Owner Type", ["First Owner", "Second Owner", "Third Owner",
                                          "Fourth & Above Owner", "Test Drive Car"], key=f"{key_prefix}_owner")
    return brand, car_model, car_age, km_driven, fuel, seller_type, transmission, owner


# ---- Streamlit "remembers" which page we're on using session_state ----
# The first time the app runs, there's no "page" set yet, so we default to "home"
if "page" not in st.session_state:
    st.session_state.page = "home"


# ================= HOME PAGE =================
if st.session_state.page == "home":
    st.title("🚗 Car Price Prediction")
    st.write("Choose what you want to do:")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="home-card">
            <h2>💰 Sell a Car</h2>
            <p>Find out what your car is worth.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Go to Sell", use_container_width=True):
            st.session_state.page = "sell"
            st.rerun()

    with col2:
        st.markdown("""
        <div class="home-card">
            <h2>🔍 Buy a Car</h2>
            <p>Check if a seller's asking price is fair.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Go to Buy", use_container_width=True):
            st.session_state.page = "buy"
            st.rerun()


# ================= SELL PAGE =================
elif st.session_state.page == "sell":
    st.title("💰 Sell — Estimate Your Car's Value")

    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    brand, car_model, car_age, km_driven, fuel, seller_type, transmission, owner = car_details_form("sell")

    if st.button("Predict Price"):
        price = predict_price(brand, car_model, car_age, km_driven, fuel, seller_type, transmission, owner)
        st.success(f"### Estimated Selling Price: ₹{price:,.0f}")
        st.caption("This is an estimate based on historical data patterns, including this specific model's typical pricing.")


# ================= BUY PAGE =================
elif st.session_state.page == "buy":
    st.title("🔍 Buy — Check If the Deal Is Fair")

    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    brand, car_model, car_age, km_driven, fuel, seller_type, transmission, owner = car_details_form("buy")
    asking_price = st.number_input("Seller's Asking Price (₹)", min_value=0, value=300000, step=5000)

    if st.button("Check Deal"):
        fair_price = predict_price(brand, car_model, car_age, km_driven, fuel, seller_type, transmission, owner)
        diff_pct = ((asking_price - fair_price) / fair_price) * 100

        st.info(f"### Estimated Fair Price: ₹{fair_price:,.0f}")

        if diff_pct > 10:
            st.error(f"⚠️ Overpriced by {diff_pct:.1f}% — consider negotiating.")
        elif diff_pct < -10:
            st.success(f"✅ Good Deal! Priced {abs(diff_pct):.1f}% below fair market value.")
        else:
            st.warning(f"👍 Fair Price — within {abs(diff_pct):.1f}% of market value.")

        