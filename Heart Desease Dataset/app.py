import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(page_title="Heart Disease Analysis", layout="wide")

st.title("❤️ Heart Disease Dataset Analysis")
st.markdown("""
This app analyzes the **Heart Disease Prediction** dataset. 
It provides an overview of the data, summary statistics, and interactive visualizations.
""")

# --- Data Loading ---
@st.cache_data
def load_data(filepath):
    df = pd.read_csv(filepath)
    # Cleaning steps identical to analysis.py
    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()
    df.columns = [col.strip().replace(' ', '_').replace('/', '_') for col in df.columns]
    return df

try:
    df = load_data("Heart_Disease_Prediction.csv")
    st.success("Data loaded successfully!")
except FileNotFoundError:
    st.error("Error: 'Heart_Disease_Prediction.csv' not found. Please make sure the file is in the same directory.")
    st.stop()

# --- Sidebar ---
st.sidebar.header("Settings")
show_raw_data = st.sidebar.checkbox("Show Raw Data", value=False)

# --- Data Overview ---
if show_raw_data:
    st.subheader("Raw Data")
    st.dataframe(df)

st.subheader("Summary Statistics")
st.write(df.describe())

# --- Visualizations ---
st.markdown("---")
st.subheader("📊 Visualizations")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Target Distribution")
    if 'Heart_Disease' in df.columns:
        fig, ax = plt.subplots()
        sns.countplot(x='Heart_Disease', data=df, ax=ax)
        st.pyplot(fig)

with col2:
    st.markdown("### Age Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['Age'], kde=True, bins=20, ax=ax)
    st.pyplot(fig)

st.markdown("### Correlation Matrix")
fig, ax = plt.subplots(figsize=(10, 8))
# Numeric only for correlation
numeric_df = df.select_dtypes(include=['float64', 'int64'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
st.pyplot(fig)


st.markdown("### Attribute Distributions")
selected_col = st.selectbox("Select Column to visualze against Heart Disease:", 
                            ['Age', 'BP', 'Cholesterol', 'Max_HR', 'ST_depression'])

if selected_col:
    fig, ax = plt.subplots()
    sns.boxplot(x='Heart_Disease', y=selected_col, data=df, ax=ax)
    st.pyplot(fig)
