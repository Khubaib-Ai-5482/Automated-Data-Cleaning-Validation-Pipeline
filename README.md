# 🧠 Data Cleaning & Anomaly Detection using Isolation Forest + Autoencoder (PyTorch)

## 📌 Overview

This project performs advanced data preprocessing using:

- Isolation Forest for outlier detection  
- KNN Imputer for handling missing values  
- Autoencoder (PyTorch) for feature reconstruction and noise reduction  

The final cleaned dataset is saved as `cleaned_data.csv`.

This pipeline is useful for real-world Machine Learning preprocessing before model training.

---

## 🚀 Features

✔ Detects outliers using Isolation Forest  
✔ Handles missing values using KNN Imputation  
✔ Applies Deep Learning (Autoencoder) for reconstruction  
✔ Saves a fully cleaned dataset  

---

## 🛠 Technologies Used

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- PyTorch  

---

## 📂 How It Works

### 1️⃣ Load Dataset
User provides the CSV file path:
```python
File_path = input("Enter File Path:")
df = pd.read_csv(File_path)
```

---

### 2️⃣ Outlier Detection
Isolation Forest detects anomalies:
- `-1` → Outlier  
- `1` → Normal data  

```python
iso = IsolationForest(contamination=0.05, random_state=42)
```

---

### 3️⃣ Missing Value Imputation
KNN Imputer fills missing numeric values:

```python
imputer = KNNImputer(n_neighbors=3)
```

---

### 4️⃣ Autoencoder (Deep Learning)

A simple feedforward Autoencoder is built using PyTorch:

**Encoder:**
- Input → 16 neurons → 8 neurons  

**Decoder:**
- 8 neurons → 16 neurons → Output  

Loss Function:
- Mean Squared Error (MSE)

Optimizer:
- Adam (learning rate = 0.01)

Training:
- 50 epochs  
- Batch size = 16  

---

### 5️⃣ Save Cleaned Data

The reconstructed dataset replaces numeric columns and saves:

```python
df.to_csv("cleaned_data.csv", index=False)
```

---

## 📊 Output

- Console displays detected outliers  
- Training loss every 10 epochs  
- Cleaned dataset saved as:

```
cleaned_data.csv
```

---

## 📦 Installation

Install required libraries:

```bash
pip install pandas numpy scikit-learn torch
```

---

## ▶️ How to Run

```bash
python main.py
```

Then enter your CSV file path when prompted.

---

## 🎯 Use Cases

- Data preprocessing before ML models  
- Noise reduction  
- Feature compression  
- Anomaly detection  
- Real-world dataset cleaning  

---

## 👨‍💻 Author

Built as part of an advanced Machine Learning + Deep Learning practice project.

---

If you found this useful, feel free to ⭐ the repository.
