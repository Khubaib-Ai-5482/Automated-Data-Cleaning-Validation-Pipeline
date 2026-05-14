# 🧹 Data Cleaning & Anomaly Detection System

A Streamlit web app that automatically cleans CSV data, fixes missing values, detects outliers, and visualizes data quality — no code required.

---

## 🔴 Problem

Real-world CSV data is often dirty:
- Missing values in numeric columns (NaN / blanks)
- Outliers that distort analysis and model training
- No quick way to visualize data quality issues
- Manual cleaning is slow and error-prone

---

## 🔵 Solution

The app automates the full data-cleaning pipeline in one file upload:

1. Loads any CSV (auto-detects utf-8, latin1, cp1252 encodings)
2. Detects & fills missing values using **KNN Imputation** (n_neighbors=3)
3. Detects outliers using **Isolation Forest** (contamination=0.05)
4. Visualizes results with 4 interactive chart types
5. Exports the cleaned CSV with one click

---

## 🟢 Output

After uploading a CSV, the app displays:

| Total Rows | Total Columns | Missing Values Fixed | Outliers Detected |
|------------|---------------|----------------------|-------------------|
| ✅ auto    | ✅ auto       | ✅ auto              | ✅ auto           |

**Charts generated:**
- 📊 **Bar Chart** — missing values per column (before cleaning)
- 📦 **Boxplot** — outlier spread across numeric features
- 📈 **Histogram** — distribution of any selected column
- 🌡️ **Heatmap** — feature correlation matrix

**Tables:**
- 🚨 Outlier rows flagged by Isolation Forest
- 📦 Cleaned data preview + ⬇ download as CSV

---

## 🟣 Skills / Tools / Libraries

| Category      | Library / Tool         | Purpose                            |
|---------------|------------------------|------------------------------------|
| Language      | Python 3.x             | Core language                      |
| Framework     | `streamlit`            | Web UI, file upload, metrics       |
| Data          | `pandas`               | DataFrame ops, CSV loading         |
| Data          | `numpy`                | Numeric type detection             |
| ML / Stats    | `scikit-learn`         | KNNImputer + IsolationForest       |
| Visualization | `matplotlib`           | Bar chart, histogram               |
| Visualization | `seaborn`              | Boxplot, correlation heatmap       |
| Encoding      | utf-8 / latin1 / cp1252| Auto-detected on CSV load          |

---

## 🚀 How to Run

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
streamlit run app.py
```

Then open your browser at `http://localhost:8501` and upload any `.csv` file.

---

## 📁 Project Structure

```
📦 project/
 ┣ 📄 app.py        ← main Streamlit app
 ┗ 📄 README.md     ← this file
```

---

## ⚙️ How It Works

```
Upload CSV
    │
    ▼
Auto-detect encoding (utf-8 → latin1 → cp1252)
    │
    ▼
Separate numeric columns
    │
    ├──► KNN Imputer → fill missing values
    │
    ├──► Isolation Forest → flag outliers
    │
    └──► Generate charts (bar, boxplot, histogram, heatmap)
    │
    ▼
Download cleaned CSV
```
