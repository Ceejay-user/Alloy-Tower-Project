import sys
from pathlib import Path
root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))

import streamlit as st
import pandas as pd
import requests
import mlflow
from mlflow.tracking import MlflowClient


API_URL = "http://localhost:8000/predict"

# --- CONFIG & PREMIUM STYLING ---
st.set_page_config(page_title="Alloy Tower | Real-Time Valuation", layout="wide")

# Mature Charcoal & Gold Theme Implementation
st.markdown("""
    <style>
    @import url('https://googleapis.com');
    
    /* Mature Grey Background for all pages */
    .stApp {
        background-color: #121416;
    }
    
    html, body, [class*="css"] { 
        font-family: 'Plus Jakarta Sans', sans-serif; 
        color: #E0E0E0;
    }

    /* High Impact Gold-White Header */
    .hero-title {
        font-size: 52px; font-weight: 800; 
        background: -webkit-linear-gradient(#fcf6ba, #bf953f);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    .hero-subtitle { color: #999; font-size: 1.2rem; margin-bottom: 40px; }

    /* Premium Gold Prediction Card */
    .prediction-card {
        background: linear-gradient(145deg, #bf953f, #fcf6ba, #b38728, #fbf5b7, #aa771c);
        border: 1px solid #d4af37;
        border-radius: 24px;
        padding: 40px;
        box-shadow: 0 15px 35px rgba(0,0,0,0.6);
        text-align: center;
        color: #1a1a1a;
    }
    .price-text {
        font-size: 56px; font-weight: 900; color: #000;
        margin: 15px 0;
        text-shadow: 1px 1px 0px rgba(255,255,255,0.3);
    }
    .conf-tag { 
        font-size: 11px; background: rgba(0,0,0,0.15); padding: 5px 12px; 
        border-radius: 50px; color: #3d2b00; font-weight: 700; letter-spacing: 1px;
    }
    .range-text {
        font-size: 18px; color: #3d2b00; font-weight: 600;
        background: rgba(255,255,255,0.2); display: inline-block;
        padding: 5px 15px; border-radius: 10px;
    }
    .confidence-sub { font-size: 12px; color: #4a3500; margin-top: 15px; font-weight: 500; }

    /* Horizontal Market Cards - Themed */
    .horizontal-listing {
        background: #1c1f22; border-radius: 12px; padding: 20px;
        margin-bottom: 15px; border-left: 5px solid #bf953f;
        display: flex; justify-content: space-between; align-items: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .listing-meta { color: #888; font-size: 14px; margin-top: 4px; }
    .address-text { color: #bf953f; font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }

    /* Complimentary Gold Predict Button */
    div.stButton > button {
        background: linear-gradient(90deg, #bf953f, #b38728) !important;
        color: #000 !important;
        border-radius: 12px !important;
        border: none !important;
        font-weight: 800 !important;
        height: 50px !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #fcf6ba, #bf953f) !important;
        transform: scale(1.02) !important;
        box-shadow: 0 5px 20px rgba(191, 149, 63, 0.4) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- UTILITY: LOAD DATA ---
@st.cache_data
def load_market_data():
    df = pd.read_csv("../data/alloy_data.csv", sep=";")
    df.columns = df.columns.str.replace('"', '').str.strip()
    return df.head(20)

# --- MLFLOW FETCHING ---
@st.cache_data
def get_mlflow_assets():
    TRACKING_URI = "http://127.0.0.1:5000"
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version("alloy_tower_model", 1)
    run_id = mv.run_id
    local_path = client.download_artifacts(run_id, "shap_importance.png", ".")
    return local_path

# --- SIDEBAR: INPUTS & NAVIGATION ---
with st.sidebar:
    st.markdown("<h2 style='color:#bf953f;'>💎 Alloy Tower</h2>", unsafe_allow_html=True)
    st.caption("Presented by **Group One**")
    st.divider()
    
    menu = st.selectbox("Navigate To:", ["Valuation Engine", "Market Explorer", "Analytics Dashboard"])
    st.divider()
    
    if menu == "Valuation Engine":
        st.subheader("Property Attributes")
        sqft = st.number_input("Square Footage", value=2000, step=50)
        beds = st.number_input("Bedrooms", 1, 15, 3)
        baths = st.number_input("Bathrooms", 1.0, 10.0, 2.0, step=0.5)
        yr_built = st.number_input("Year Built", 1900, 2026, 1995)
        assessed = st.number_input("Assessed Value ($)", value=350000, step=5000)
        tax = st.number_input("Annual Tax ($)", value=4500, step=100)
        city = st.selectbox("City", ["Kansas City", "Honolulu", "Pittsburgh"])
        calc_btn = st.button("🚀 Predict Real-Time Value")

# --- PAGE LOGIC ---
if menu == "Valuation Engine":
    st.markdown('<h1 class="hero-title">Property Valuation</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Unified Real Estate Intelligence Engine</p>', unsafe_allow_html=True)

    if 'calc_btn' in locals() and calc_btn:
        payload = {
            "sqft": sqft, "bedrooms": beds, "bathrooms": baths,
            "latitude": 39.0, "longitude": -94.0, "city": city,
            "county": "Jackson", "zip_code": 64111, "property_type": "Single Family",
            "state": "MO", "assessed_value": assessed, "annual_tax": tax,
            "lot_size_sqft": 5000, "year_built": yr_built
        }
        
        try:
            res = requests.post(API_URL, json=payload)
            data = res.json()
            
            st.markdown(f"""
                <div class="prediction-card">
                    <span class="conf-tag">ALLOY TOWER PREMIER ESTIMATE</span>
                    <div class="price-text">${data['price']:,}</div>
                    <div class="range-text">
                        Market Range: ${data['lower_bound']:,} — ${data['upper_bound']:,}
                    </div>
                    <div class="confidence-sub">
                        Dynamic Confidence Interval: ±{data['confidence_interval_pct']}% | Model v{data['model_version']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
        except:
            st.error("Backend Offline: Check FastAPI Port 8000")

    st.divider()
    st.subheader("Interpretability Layer (SHAP)")
    try:
        shap_img = get_mlflow_assets()
        st.image(shap_img)
    except:
        st.warning("Connect to MLflow to display SHAP analysis.")
    st.info("Global Feature Importance: Assessed Value & Sqft are primary drivers.")

elif menu == "Market Explorer":
    st.markdown('<h1 class="hero-title">Market Explorer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="hero-subtitle">Top 20 Verified Listings with Full Geo-Data</p>', unsafe_allow_html=True)
    
    listings = load_market_data()
    
    for _, row in listings.iterrows():
        c_city = str(row['city']).replace('"', '')
        c_state = str(row['state']).replace('"', '')
        c_address = str(row['full_address']).replace('"', '')
        c_price = str(row['last_sale_price']).replace('"', '')
        
        st.markdown(f"""
            <div class="horizontal-listing">
                <div>
                    <span class="address-text">{c_address}</span><br>
                    <b style="font-size:20px; color:#fff;">{c_city}, {c_state}</b><br>
                    <span class="listing-meta">{row['sqft']} sqft • {row['bedrooms']} Beds • Built {row['year_built']}</span>
                </div>
                <div style="text-align: right;">
                    <span style="color:#bf953f; font-weight:700; font-size:24px;">${c_price}</span><br>
                    <span style="font-size:10px; color:#555; font-weight:bold;">MARKET LEDGER PRICE</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

elif menu == "Analytics Dashboard":
    st.markdown('<h1 class="hero-title">Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.components.v1.iframe("https://app.powerbi.com/links/rXjLEc4Ela?ctid=12928023-fac9-4d17-9e96-ee99e2465299&pbi_source=linkShare", height=800)
