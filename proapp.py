import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# --- Page Config & Styling ---
st.set_page_config(
    page_title="AI COVID-19 Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a professional look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- Sidebar Content ---
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/000000/medical-doctor.png")
    st.title("Project Details")
    st.info("""
    **Goal:** Use Machine Learning (KNN) to predict COVID-19 risk based on patient symptoms.
    
    **Project Steps:**
    1. Data Cleaning (Pandas)
    2. Visual Analysis (Matplotlib)
    3. Model Training (KNN)
    4. Interactive Web App (Streamlit)
    """)
    st.divider()
    st.caption("Developed for Health Data Science Clas by Faizan Ali Siddiqui")

# --- Step 1: Clean the Data ---
@st.cache_data
def load_and_clean():
    df = pd.read_csv('patient.csv')
    # Focus on the 6 key columns
    cols = ['sex', 'pneumonia', 'age', 'diabetes', 'asthma', 'outcome']
    df = df[cols]
    
    # Cleaning: Convert 2 (No) to 0 (No). 1 remains 1 (Yes).
    for col in ['sex', 'pneumonia', 'diabetes', 'asthma', 'outcome']:
        df[col] = df[col].replace({2: 0})
        # Remove outliers/invalid codes
        df = df[df[col].isin([0, 1])]
    return df

# --- Step 3: Train the Brain (KNN) ---
@st.cache_resource
def train_brain(df):
    X = df.drop('outcome', axis=1)
    y = df['outcome']
    
    # 80/20 Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # KNN Algorithm
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, knn.predict(X_test))
    return knn, acc

# Load resources
try:
    data = load_and_clean()
    model, accuracy = train_brain(data)
except FileNotFoundError:
    st.error("Missing 'patient.csv' file. Please upload it to the directory.")
    st.stop()

# --- Main Dashboard ---
st.title("🏥 AI COVID-19 Health Assessment")
st.markdown("---")

# Metrics Row
m1, m2, m3 = st.columns(3)
m1.metric("Model Algorithm", "KNN (K-Nearest)")
m2.metric("Training Split", "80% Train / 20% Test")
m3.metric("Model Accuracy", f"{accuracy:.1%}")

# --- Step 2: Show the Data Visualizations ---
st.subheader("📊 Population Health Insights")
v1, v2 = st.columns(2)

with v1:
    st.markdown("**Outcome Distribution**")
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    counts = data['outcome'].value_counts()
    sns.barplot(x=['Negative', 'Positive'], y=counts.values, palette="Blues_d", ax=ax1)
    ax1.set_ylabel("Number of Patients")
    st.pyplot(fig1)

with v2:
    st.markdown("**Age Distribution (COVID+ Cases)**")
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.histplot(data[data['outcome']==1]['age'], bins=15, kde=True, color="#ff4b4b", ax=ax2)
    ax2.set_xlabel("Age")
    st.pyplot(fig2)

st.divider()

# --- Step 4: Make the Web App ---
st.subheader("🔍 Personalized Risk Assessment")
st.write("Enter the details below to generate a prediction.")

# Form for user input
with st.container():
    col_a, col_b = st.columns(2)
    
    with col_a:
        user_age = st.slider("Select Patient Age", 0, 110, 30)
        user_gender = st.radio("Biological Gender", ["Male", "Female"], horizontal=True)
        user_fever = st.selectbox("Current Fever Symptoms?", ["No", "Yes"])

    with col_b:
        user_pneumonia = st.selectbox("Diagnosed with Pneumonia?", ["No", "Yes"])
        user_diabetes = st.selectbox("History of Diabetes?", ["No", "Yes"])
        user_asthma = st.selectbox("History of Asthma?", ["No", "Yes"])

    # Prediction Logic
    if st.button("RUN AI PREDICTION"):
        # Map inputs to numeric
        input_row = [[
            1 if user_gender == "Female" else 0,
            1 if user_pneumonia == "Yes" else 0,
            user_age,
            1 if user_diabetes == "Yes" else 0,
            1 if user_asthma == "Yes" else 0
        ]]
        
        prediction = model.predict(input_row)
        
        # Display Result with Visual Feedback
        st.markdown("---")
        if prediction[0] == 1:
            st.error("### 🚩 Result: High Risk Predicted")
            st.write("Our KNN model identifies a pattern similar to COVID-19 positive patients. We recommend seeking medical advice.")
        else:
            st.success("### ✅ Result: Low Risk Predicted")
            st.write("Based on the provided health indicators, you are currently in the low-risk category.")

st.markdown("---")
st.caption("⚠️ **Disclaimer:** This tool is made by Faizan Ali Siddiqui for educational purposes only and uses a machine learning model based on historical Kaggle data. It is not a substitute for professional medical diagnosis.")