import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Churn Dashboard", layout="wide")

# ---------------- LOGIN ----------------
def login():
    st.title("🔐 Admin Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state["login"] = True
        else:
            st.error("Invalid credentials")

if "login" not in st.session_state:
    st.session_state["login"] = False

if not st.session_state["login"]:
    login()
    st.stop()

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.fillna(df.median(numeric_only=True), inplace=True)
    return df

df = load_data()

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/churn_model.pkl")
columns = joblib.load("models/columns.pkl")

# ---------------- SIDEBAR FILTER ----------------
st.sidebar.header("🔎 Filters")

contract_filter = st.sidebar.multiselect(
    "Contract Type",
    options=df['Contract'].unique(),
    default=df['Contract'].unique()
)

df_filtered = df[df['Contract'].isin(contract_filter)]

# ---------------- TITLE ----------------
st.title("📊 Customer Churn Dashboard")

# ---------------- KPI ----------------
col1, col2, col3 = st.columns(3)

churn_rate = df_filtered['Churn'].value_counts(normalize=True).get('Yes', 0) * 100

col1.metric("Total Customers", len(df_filtered))
col2.metric("Churn Rate", f"{churn_rate:.2f}%")
col3.metric("Avg Monthly Charges", f"{df_filtered['MonthlyCharges'].mean():.2f}")

# ---------------- CHARTS ----------------
st.subheader("📊 Churn Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(x='Churn', data=df_filtered, ax=ax1)
st.pyplot(fig1)

st.subheader("📊 Churn by Contract")
fig2, ax2 = plt.subplots()
sns.countplot(x='Contract', hue='Churn', data=df_filtered, ax=ax2)
plt.xticks(rotation=30)
st.pyplot(fig2)

st.subheader("💰 Monthly Charges vs Churn")
fig3, ax3 = plt.subplots()
sns.boxplot(x='Churn', y='MonthlyCharges', data=df_filtered, ax=ax3)
st.pyplot(fig3)

st.subheader("📆 Tenure Distribution")
fig4, ax4 = plt.subplots()
sns.histplot(df_filtered['tenure'], bins=30, kde=True, ax=ax4)
st.pyplot(fig4)

st.subheader("🌐 Churn by Internet Service")
fig5, ax5 = plt.subplots()
sns.countplot(x='InternetService', hue='Churn', data=df_filtered, ax=ax5)
plt.xticks(rotation=30)
st.pyplot(fig5)
# ---------------- DOWNLOAD REPORT ----------------
st.subheader("📥 Download Data")

csv = df_filtered.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Filtered Data as CSV",
    data=csv,
    file_name="churn_report.csv",
    mime="text/csv"
)

# ---------------- PREDICTION ----------------
st.subheader("🔮 Predict Customer Churn")

tenure = st.slider("Tenure", 1, 72)
monthly = st.number_input("Monthly Charges", 0.0, 200.0)
total = st.number_input("Total Charges", 0.0, 10000.0)

contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# Prepare input
input_dict = {col: 0 for col in columns}

if "tenure" in input_dict:
    input_dict["tenure"] = tenure
if "MonthlyCharges" in input_dict:
    input_dict["MonthlyCharges"] = monthly
if "TotalCharges" in input_dict:
    input_dict["TotalCharges"] = total

for col in columns:
    if contract in col:
        input_dict[col] = 1
    if internet in col:
        input_dict[col] = 1

input_df = pd.DataFrame([input_dict])

if st.button("Predict"):
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.error("⚠️ Customer likely to CHURN")
    else:
        st.success("✅ Customer likely to STAY")