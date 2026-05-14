import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import KNNImputer
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Data Cleaning & Anomaly Detection", layout="wide")
st.title("🧹 Data Cleaning & Anomaly Detection System")


# ---------------- SAFE CSV LOADER ----------------
def load_csv(file):
    encodings = ["utf-8", "latin1", "cp1252"]
    for enc in encodings:
        try:
            file.seek(0)
            return pd.read_csv(file, encoding=enc)
        except Exception:
            continue
    file.seek(0)
    return pd.read_csv(file, encoding_errors="ignore")


# ---------------- UPLOAD FILE ----------------
uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file:
    df = load_csv(uploaded_file)

    st.subheader("📊 Raw Data Preview")
    st.dataframe(df.head())

    # ---------------- NUMERIC COLUMNS ----------------
    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(num_cols) == 0:
        st.warning("No numeric columns found. Cleaning and analysis require at least one numeric column.")
        st.stop()

    # ---------------- MISSING VALUES ----------------
    missing_before = df[num_cols].isnull().sum()

    imputer = KNNImputer(n_neighbors=3)
    df_cleaned = df.copy()
    df_cleaned[num_cols] = imputer.fit_transform(df[num_cols])

    missing_after = df_cleaned[num_cols].isnull().sum()

    # ---------------- OUTLIERS ----------------
    iso = IsolationForest(contamination=0.05, random_state=42)
    df_cleaned["outlier_flag"] = iso.fit_predict(df_cleaned[num_cols])

    outlier_count = (df_cleaned["outlier_flag"] == -1).sum()
    total_missing_before = int(missing_before.sum())
    total_missing_after = int(missing_after.sum())

    # ---------------- SUMMARY ----------------
    st.markdown("---")
    st.subheader("📋 Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Rows", len(df_cleaned))
    with col2:
        st.metric("Total Columns", len(df_cleaned.columns) - 1)  # exclude outlier_flag
    with col3:
        st.metric("Missing Values Fixed", total_missing_before)
    with col4:
        st.metric("Outliers Detected", outlier_count)

    # ---------------- CHARTS ----------------
    st.markdown("---")
    st.subheader("📊 Visual Insights")

    col1, col2 = st.columns(2)

    # Missing Values Before Cleaning
    with col1:
        st.markdown("**Missing Values (Before Cleaning)**")
        has_missing = missing_before[missing_before > 0]
        if not has_missing.empty:
            fig, ax = plt.subplots(figsize=(3.5, 2))        # ← chhota kiya (5,3) se
            has_missing.plot(kind="bar", ax=ax, color="steelblue")
            ax.set_ylabel("Count", fontsize=7)
            ax.tick_params(labelsize=6)
            plt.xticks(rotation=45, ha="right", fontsize=6)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.success("✅ No missing values found in numeric columns.")

    # Outlier Distribution (Boxplot)
    with col2:
        st.markdown("**Outlier Distribution (Boxplot)**")
        fig, ax = plt.subplots(figsize=(3.5, 2))             # ← chhota kiya (5,3) se
        plot_cols = num_cols[:6]  # limit to 6 columns to avoid clutter
        sns.boxplot(data=df_cleaned[plot_cols], ax=ax, palette="Set2")
        ax.tick_params(labelsize=6)
        plt.xticks(rotation=45, ha="right", fontsize=6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Feature Distribution (Histogram)
    st.markdown("**Feature Distribution**")
    selected_col = st.selectbox("Select a column to view distribution:", num_cols)
    fig, ax = plt.subplots(figsize=(4, 2.5))                 # ← chhota kiya (6,3) se
    df_cleaned[selected_col].hist(bins=25, ax=ax, color="steelblue", edgecolor="white")
    ax.set_xlabel(selected_col, fontsize=7)
    ax.set_ylabel("Frequency", fontsize=7)
    ax.tick_params(labelsize=6)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Correlation Heatmap
    if len(num_cols) >= 2:
        st.markdown("**Correlation Heatmap**")
        fig, ax = plt.subplots(figsize=(4.5, 3))             # ← chhota kiya (7,5) se
        corr_matrix = df_cleaned[num_cols].corr()
        sns.heatmap(
            corr_matrix,
            cmap="coolwarm",
            ax=ax,
            annot=len(num_cols) <= 10,  # show annotations only if not too many columns
            fmt=".2f",
            linewidths=0.5,
            annot_kws={"size": 6}                            # ← annotation font chhota
        )
        ax.tick_params(labelsize=6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ---------------- OUTLIER DETAILS ----------------
    st.markdown("---")
    st.subheader("🚨 Detected Outliers")
    outliers_df = df_cleaned[df_cleaned["outlier_flag"] == -1].drop(columns=["outlier_flag"])
    if not outliers_df.empty:
        st.write(f"{len(outliers_df)} outlier rows detected:")
        st.dataframe(outliers_df)
    else:
        st.success("No outliers detected.")

    # ---------------- CLEANED DATA ----------------
    st.markdown("---")
    st.subheader("📦 Cleaned Data Preview")

    # Drop the outlier_flag column for display and download
    display_df = df_cleaned.drop(columns=["outlier_flag"])
    st.dataframe(display_df.head())

    # ---------------- DOWNLOAD ----------------
    csv = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Cleaned Data",
        data=csv,
        file_name="cleaned_data.csv",
        mime="text/csv",
        use_container_width=True
    )

else:
    st.info("📂 Upload a CSV file to start analysis.")