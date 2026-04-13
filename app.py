import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

st.title("⚡ Energy Consumption Prediction System")

# Load dataset
df = pd.read_csv("KAG_energydata_complete.csv")

# Prepare data
df['date'] = pd.to_datetime(df['date'])
df['Hour'] = df['date'].dt.hour

# ---------------- MODEL ----------------
X = df[['T1', 'RH_1', 'T2', 'RH_2', 'Hour']]
y = df['Appliances']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)

st.success(f"✅ Model Accuracy (R² Score): {score:.2f}")

# ---------------- PREDICTION AT TOP ----------------

st.header("🔮 Predict Energy Usage")

col1, col2 = st.columns(2)

with col1:
    temp = st.slider("Temperature (°C)", 0.0, 50.0, 25.0)
    hour = st.slider("Hour of Day", 0, 23, 12)

with col2:
    ac = st.checkbox("AC ON")
    lights = st.checkbox("Lights ON")
    appliances = st.checkbox("Other Appliances ON")

# Convert checkbox to numbers
ac_val = 1 if ac else 0
lights_val = 1 if lights else 0
appliances_val = 1 if appliances else 0

# Simple logic to map inputs (since model trained differently)
input_data = [[temp, ac_val*50, temp-2, lights_val*40, hour]]

if st.button("Predict Energy"):
    result = model.predict(input_data)
    st.success(f"⚡ Estimated Energy Consumption: {result[0]:.2f} units")

# ---------------- DATASET ----------------

st.header("📊 Dataset Preview")
rows = st.slider("Select number of rows to view", 5, 50, 15)
st.write(df.head(rows))


st.header("📈 Data Visualization")

st.subheader("Energy Usage Over Time")
fig1 = plt.figure()
plt.plot(df['Appliances'])
st.pyplot(fig1)

st.subheader("Energy Usage by Hour")
fig2 = plt.figure()
df.groupby('Hour')['Appliances'].mean().plot(kind='bar')
st.pyplot(fig2)

st.subheader("Energy Distribution")
fig3 = plt.figure()
labels = ['Appliances', 'Lights']
sizes = [df['Appliances'].sum(), df['lights'].sum()]
plt.pie(sizes, labels=labels, autopct='%1.1f%%')
st.pyplot(fig3)

st.subheader("Correlation Heatmap")
fig4 = plt.figure()
sns.heatmap(df.corr(), cmap='coolwarm')
st.pyplot(fig4)