import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model/fraud_model.pkl")

model = load_model()

# Sidebar - Information and Instructions
with st.sidebar:
    st.header("📋 About")
    st.write("""
    This machine learning model detects credit card fraud using:
    - **Algorithm:** Logistic Regression
    - **Features:** 30 transaction characteristics
    - **Training Data:** Credit card transaction dataset
    """)
    
    st.divider()
    
    st.header("🔍 Feature Categories")
    st.write("""
    The model analyzes 30 normalized features (V1-V28) plus:
    - **Time:** Seconds elapsed since first transaction
    - **Amount:** Transaction amount in dollars
    """)
    
    st.divider()
    
    st.header("💡 Quick Tips")
    st.write("""
    - Features should be normalized/scaled values
    - Use "Sample Data" to test the model
    - Check confidence scores for model certainty
    """)

# Main content
st.title("💳 Credit Card Fraud Detection System")
st.markdown("**Real-time transaction classification using Machine Learning**")

# Create tabs for different input methods
tab1, tab2, tab3 = st.tabs(["🔧 Manual Input", "📊 Sample Data", "📈 Batch Predictions"])

# TAB 1: Manual Input
with tab1:
    st.subheader("Enter Transaction Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Normalized Features (V1-V15)**")
        v_features_1 = []
        for i in range(15):
            val = st.number_input(
                f"Feature V{i+1}", 
                value=0.0, 
                step=0.1,
                key=f"v{i+1}"
            )
            v_features_1.append(val)
    
    with col2:
        st.write("**Normalized Features (V16-V28)**")
        v_features_2 = []
        for i in range(13):
            val = st.number_input(
                f"Feature V{i+16}", 
                value=0.0, 
                step=0.1,
                key=f"v{i+16}"
            )
            v_features_2.append(val)
    
    st.divider()
    
    # Additional features
    col3, col4 = st.columns(2)
    with col3:
        time_val = st.number_input("Time (seconds since first transaction)", value=0.0, step=1.0)
    with col4:
        amount_val = st.number_input("Amount ($)", value=0.0, step=0.01, min_value=0.0)
    
    # Combine all inputs
    inputs = v_features_1 + v_features_2 + [time_val, amount_val]
    
    if st.button("🔍 Predict Fraud Status", key="predict_manual"):
        try:
            prediction = model.predict([inputs])[0]
            probability = model.predict_proba([inputs])[0]
            
            st.divider()
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error("⚠️ **FRAUDULENT TRANSACTION**", icon="🚨")
                    st.metric("Fraud Risk", f"{probability[1]*100:.1f}%")
                else:
                    st.success("✅ **LEGITIMATE TRANSACTION**", icon="✔️")
                    st.metric("Fraud Risk", f"{probability[1]*100:.1f}%")
            
            with col2:
                st.info(f"**Confidence:** {max(probability)*100:.1f}%")
                st.write(f"**Legitimate Score:** {probability[0]*100:.1f}%")
                st.write(f"**Fraud Score:** {probability[1]*100:.1f}%")
        
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")

# TAB 2: Sample Data
with tab2:
    st.subheader("Test with Sample Data")
    
    # Example transactions
    sample_data = {
        "Sample Legitimate": np.concatenate([np.random.randn(28) * 0.5, [1000, 50]]),
        "Sample Suspicious": np.concatenate([np.random.randn(28) * 2, [500, 5000]]),
        "Sample Fraudulent": np.concatenate([np.random.randn(28) * 3, [100, 10000]]),
    }
    
    selected_sample = st.selectbox(
        "Choose a sample transaction:",
        list(sample_data.keys())
    )
    
    sample_input = sample_data[selected_sample]
    
    if st.button("📊 Test Sample", key="predict_sample"):
        prediction = model.predict([sample_input])[0]
        probability = model.predict_proba([sample_input])[0]
        
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ **FRAUDULENT TRANSACTION**", icon="🚨")
            else:
                st.success("✅ **LEGITIMATE TRANSACTION**", icon="✔️")
        
        with col2:
            st.metric("Fraud Probability", f"{probability[1]*100:.1f}%")
            st.metric("Confidence", f"{max(probability)*100:.1f}%")

# TAB 3: Batch Predictions
with tab3:
    st.subheader("Analyze Multiple Transactions")
    
    num_transactions = st.slider("Number of transactions to analyze:", 1, 10, 5)
    
    if st.button("🔍 Generate & Analyze Random Transactions"):
        # Generate random transactions
        transactions = np.random.randn(num_transactions, 30) * 0.5
        
        predictions = model.predict(transactions)
        probabilities = model.predict_proba(transactions)
        
        # Create results dataframe
        results_df = pd.DataFrame({
            "Transaction ID": [f"TXN_{i:03d}" for i in range(num_transactions)],
            "Prediction": ["🚨 Fraud" if p == 1 else "✅ Legitimate" for p in predictions],
            "Fraud Risk %": [f"{prob[1]*100:.1f}%" for prob in probabilities],
            "Confidence %": [f"{max(prob)*100:.1f}%" for prob in probabilities]
        })
        
        st.dataframe(results_df, use_container_width=True)
        
        # Summary statistics
        fraud_count = sum(predictions)
        st.divider()
        st.write("**Summary Statistics**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Transactions", num_transactions)
        col2.metric("Fraudulent", fraud_count)
        col3.metric("Legitimate", num_transactions - fraud_count)
