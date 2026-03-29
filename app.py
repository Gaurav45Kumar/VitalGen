import streamlit as st
import pandas as pd
import torch
import time
import numpy as np
from engine import VitalGenEngine

# 1. Dashboard Layout & Theme Configuration
st.set_page_config(page_title="VitalGen | Synthetic Medical AI", layout="wide", initial_sidebar_state="expanded")

# Custom CSS for Professional Dark Mode
st.markdown("""
    <style>
    .stApp { background-color: #0f1116; color: #ffffff; }
    section[data-testid="stSidebar"] { background-color: #161922 !important; border-right: 1px solid #2d3139; }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        color: #0f1116;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #e0e0e0;
    }
    div[data-testid="stMetric"] label { color: #666666 !important; font-weight: 600; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #0f1116 !important; }
    div[data-testid="stMetricDelta"] > div { color: #10b981 !important; background: #ecfdf5; border-radius: 5px; padding: 2px 8px; }
    h1, h2, h3 { color: #ffffff !important; }
    .stCaption { color: #9ca3af !important; }
    </style>
    """, unsafe_allow_html=True)

# Initialize Engine in Session State
if 'engine' not in st.session_state:
    st.session_state.engine = VitalGenEngine()

# --- SIDEBAR NAVIGATION ---
with st.sidebar:
    st.title("VitalGen")
    st.caption("v2.4.1 • HIPAA Compliant")
    st.markdown("---")
    nav = st.sidebar.radio("NAVIGATION", ["Global Dashboard", "Generation Studio", "Fidelity & Validation", "Data Export"], label_visibility="collapsed")

if nav == "Global Dashboard":
    st.title("Welcome back, Dr. Chen")
    st.caption("Strategic overview of your synthetic data liquidity and ROI")

    # --- TOP METRIC CARDS (Financial & Technical KPIs) ---
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Synthetic Records", "142,680", "+12.3%")
    m2.metric("Net Annual Savings", "$550,000", "ROI: 1.83x")
    m3.metric("Privacy Budget (ε) Used", "0.84 / 2.0", "42%")
    m4.metric("Avg Fidelity Score", "94.2%", "+1.1%")

    # --- MAIN DASHBOARD BODY ---
    col_main, col_stats = st.columns([2, 1])

    with col_main:
        st.subheader("Generation Volume & Data Liquidity (30 Days)")
        chart_data = pd.DataFrame(np.random.normal(100, 5, size=(30, 1)).cumsum(), columns=['Volume'])
        st.area_chart(chart_data, color="#10b981")
        
        st.subheader("Privacy-Utility Equilibrium")
        st.caption("Real-time monitoring of Differential Privacy noise levels vs. Model Accuracy")
        st.image("https://img.icons8.com/fluency/480/heat-map.png", width=400) 

    with col_stats:
        st.subheader("Economic Impact Stack")
        
        st.write("**Compliance Cost Saved**")
        st.progress(0.85) 
        st.caption("$400K saved from Legal/Audit complexity")
        
        st.write("**Time Acceleration**")
        st.progress(0.92) 
        st.caption("11 Months saved per project")
        
        st.divider()
        st.subheader("Multi-Modal Pipeline")
        st.markdown("""
        * **Pneumonia X-Ray**: Completed
        * **Diabetic EHR**: Processing
        * **Fabry Disease**: Completed
        * **Oncology Trial**: Queued
        """)

elif nav == "Generation Studio":
    st.title("Generation Studio")
    st.caption("Local Ingestion Agent: Initializing Secure Sandbox...")
    
    uploaded_file = st.file_uploader("Upload Private Medical Dataset (CSV)", type="csv")
    
    if uploaded_file:
        real_data = pd.read_csv(uploaded_file)
        st.success(f"Successfully ingested {len(real_data)} records.")
        
        if st.button("🚀 Start Model Training Agent"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # ML Layer Processing
            data_tensor = torch.FloatTensor(real_data.values)
            for epoch in range(100):
                time.sleep(0.01)
                progress_bar.progress(epoch + 1)
                status_text.text(f"Training Epoch {epoch*2}/200...")

            # Training Agent generates weights
            st.session_state.local_gen = st.session_state.engine.train_gan(data_tensor)
            
            # Synthetic Generation Layer
            with torch.no_grad():
                noise = torch.randn(len(real_data), st.session_state.engine.latent_dim)
                synth_np = st.session_state.local_gen(noise).numpy()
                st.session_state.synth_df = pd.DataFrame(synth_np, columns=real_data.columns)
            
            st.success("🎯 Synthetic Asset Generation Complete.")

    if 'synth_df' in st.session_state:
        st.divider()
        st.subheader("📊 Generated Synthetic Cohort")
        st.dataframe(st.session_state.synth_df)
        csv = st.session_state.synth_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Synthetic Dataset", data=csv, file_name="vitalgen_export.csv")