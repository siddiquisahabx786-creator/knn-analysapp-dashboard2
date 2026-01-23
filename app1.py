import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="AI COVID-19 Health Assistant",
    page_icon="🩺",
    layout="wide"
)

# ================= SIDEBAR =================
with st.sidebar:
    st.title("🩺 AI Health Project")
    uploaded_file = st.file_uploader(
        "📂 Upload CSV or Excel file",
        type=["csv", "xlsx"]
    )
    st.caption("👨‍💻 Developed by **Faizan Ali Siddiqui**")

st.title("🩺 AI-Powered COVID-19 Health Assessment")
st.divider()

# ================= STOP IF NO FILE =================
if uploaded_file is None:
    st.info("👈 Upload a dataset to continue")
    st.stop()

# ================= LOAD FILE SAFELY =================
df = None   # 👈 CRITICAL LINE (fixes your error)

try:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file, encoding="latin1")
    elif uploaded_file.name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error("❌ Failed to read file")
    st.code(str(e))
    st.stop()

# ================= ENSURE DF EXISTS =================
if df is None:
    st.error("❌ DataFrame was not created")
    st.stop()

# ================= CLEAN COLUMN NAMES =================
df.columns = df.columns.str.strip().str.lower()

st.write("📌 **Detected Columns:**", list(df.columns))

# ================= REQUIRED COLUMNS =================
required_cols = ['sex', 'pneumonia', 'age', 'diabetes', 'asthma', 'outcome']
missing = [c for c in required_cols if c not in df.columns]

if missing:
    st.error(f"❌ Missing required columns: {missing}")
    st.stop()

# ================= DATA CLEANING =================
df = df[required_cols].dropna()

for col in ['sex', 'pneumonia', 'diabetes', 'asthma', 'outcome']:
    df[col] = df[col].replace({2: 0})
    df = df[df[col].isin([0, 1])]

df['age'] = df['age'].clip(0, 110)

if df.empty:
    st.error("❌ Dataset empty after cleaning")
    st.stop()

# ================= TRAIN MODEL =================
X = df.drop('outcome', axis=1)
y = df['outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# ================= METRICS =================
c1, c2, c3 = st.columns(3)
c1.metric("Model", "KNN")
c2.metric("Split", "80 / 20")
c3.metric("Accuracy", f"{accuracy*100:.1f}%")

# ================= VISUALS =================
st.subheader("📊 Data Insights")

v1, v2 = st.columns(2)

with v1:
    fig, ax = plt.subplots()
    sns.countplot(x='outcome', data=df, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Negative", "Positive"])
    st.pyplot(fig)

with v2:
    fig, ax = plt.subplots()
    sns.histplot(
        data=df[df['outcome'] == 1],
        x='age',
        bins=15,
        kde=True,
        ax=ax
    )
    st.pyplot(fig)

# ================= USER INPUT =================
st.subheader("🔍 Personal Risk Prediction")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 0, 110, 25)
    gender = st.radio("Gender", ["Male", "Female"])
    pneumonia = st.selectbox("Pneumonia", ["No", "Yes"])

with col2:
    diabetes = st.selectbox("Diabetes", ["No", "Yes"])
    asthma = st.selectbox("Asthma", ["No", "Yes"])

if st.button("🔎 Predict Risk"):
    user_df = pd.DataFrame([{
        "sex": 1 if gender == "Female" else 0,
        "pneumonia": 1 if pneumonia == "Yes" else 0,
        "age": age,
        "diabetes": 1 if diabetes == "Yes" else 0,
        "asthma": 1 if asthma == "Yes" else 0
    }])

    result = model.predict(user_df)[0]

    if result == 1:
        st.error("🚩 High Risk — Consult a doctor")
    else:
        st.success("✅ Low Risk")

st.markdown("---")
st.caption("⚠️ Educational Project — Not Medical Advice")
