# 📈 AAPL Stock Price Prediction – MLP vs RNN vs LSTM  
### Deep Learning Time-Series Forecasting + LSTM Implemented From Scratch

This project applies deep learning techniques to predict **Apple (AAPL)** stock prices using historical market data.  
Three models are compared — **MLP**, **Vanilla RNN**, and **LSTM** — and the best-performing architecture (LSTM) is then **rebuilt from scratch using NumPy**, demonstrating a deeper understanding of recurrent neural networks.

The project covers the full end-to-end ML pipeline: data collection, preprocessing, windowing, training, evaluation, visualization, and custom model implementation.

---

## 📘 Project Overview

### ✔ Data Source  
Stock price data for **AAPL (2012–2025)** is downloaded using `yfinance`.

### ✔ Models Built
- **MLP (Multi-Layer Perceptron)**  
- **Vanilla RNN (Recurrent Neural Network)**  
- **LSTM (Long Short-Term Memory)**  
- **LSTM From Scratch (NumPy implementation)**

### ✔ Forecasting Setup
- Sliding window approach  
- **Input:** Last 10 days’ prices  
- **Output:** Predicted next 5 days  
- Train/validation/test split  
- MinMax scaling  

### ✔ Evaluation Metrics
- MAE  
- RMSE  
- R² Score  
- MAPE  
- Directional Accuracy  
- Prediction vs Actual plots  

---

## 📂 Repository Structure

```
stock-price-prediction/
│
├── stock_price_prediction.ipynb      # Main notebook (EDA + models)
├── stock_price_prediction_rl.py      # Python script version
├── Readme.pdf                          # Academic documentation
│
├── outputs/                            # Saved visualizations
│   ├── plot_1.png
│   ├── plot_2.png
│   ├── plot_3.png
│   ├── plot_4.png
│   └── plot_5.png
│   └── plot_6.png
│   └── plot_7.png
│   └── plot_8.png
│   └── plot_9.png
│   └── plot_10.png
│
└── README.md
```

---

## 🛠️ Tech Stack

- **Python 3**
- **NumPy**
- **Pandas**
- **Matplotlib / Seaborn**
- **scikit-learn**
- **TensorFlow / Keras**
- **yfinance (data download)**

---

## 🔍 Methodology

### **1️⃣ Data Collection & Preprocessing**
- Fetch AAPL OHLCV data  
- Keep only the *Close* price  
- Scale using MinMaxScaler  
- Create time-windowed sequences (10 → 5 days)  
- Split into train, validation, test  

### **2️⃣ MLP Model**
- Flattened time window  
- Dense layers  
- ReLU activations  
- Good baseline but limited temporal memory  

### **3️⃣ Vanilla RNN**
- Single RNN layer  
- Captures temporal relationships  
- Better than MLP but unstable for long sequences  

### **4️⃣ LSTM Model**
- Handles long-term dependencies  
- Most consistent predictions  
- Best scores across all metrics  

### **5️⃣ LSTM Rebuilt From Scratch**
The project manually implements:
- Forget, Input, Output gates  
- Cell state calculations  
- Hidden state updates  
- Weight matrices  
- Forward pass loops  

This demonstrates deep understanding of LSTM internals.

---

## 📊 Results Summary

| Model | RMSE | MAE | R² Score | Directional Accuracy |
|-------|------|-----|-----------|------------------------|
| **MLP** | Moderate | Moderate | Fair | ~50–55% |
| **RNN** | Better | Better | Improved | ~55–60% |
| **LSTM** | **Best** | **Best** | **Strongest** | **65–70%** |

> LSTM clearly outperforms MLP and RNN.  
> The custom LSTM implementation achieves similar directional accuracy, validating correctness.

---

## 📈 Visual Outputs

The `outputs/` folder includes:
- Predicted vs Actual plots  
- Training curves (loss/accuracy)  
- Sequence window visualizations  
- Model comparison tables  

These help analyze model performance visually and statistically.

---

## ▶️ How to Run the Project

### **Option A — Run the Notebook**
Open:

```
stock_price_prediction.ipynb
```

and execute sequentially.

### **Option B — Run the Python Script**

Install dependencies:

```bash
pip install numpy pandas matplotlib yfinance tensorflow scikit-learn
```

Run the script:

```bash
python stock_price_prediction_rl.py
```

---

## 🎓 Academic Context

- **Type:** Deep Learning Project  
- **Topic:** Time-Series Forecasting  
- **Dataset:** AAPL Stock Prices  
- **Goal:** Compare deep learning architectures and implement LSTM manually  
- **Skills Demonstrated:**  
  - Sequence modeling  
  - Deep learning architecture comparison  
  - Custom model implementation  
  - Real-world forecasting workflow  

---

## 📄 License
This project is for academic and learning purposes.

