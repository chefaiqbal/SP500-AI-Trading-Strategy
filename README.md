# 📈 S&P 500 AI Trading Strategy

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green?style=for-the-badge)
![Finance](https://img.shields.io/badge/Finance-Algorithmic%20Trading-orange?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red?style=for-the-badge)

A quantitative finance project that leverages **Machine Learning** to predict stock price movements and outperform the **S&P 500 index**.

---

## 🚀 Project Overview

This project builds an end-to-end algorithmic trading pipeline. It processes historical stock data, engineers technical indicators, trains a machine learning model to predict future returns, and backtests a trading strategy against the market benchmark.

### ✨ Key Features
*   **🧠 Machine Learning Model:** Uses a **Random Forest Classifier** to predict price direction (Up/Down).
*   **🛡️ Leakage Prevention:** Implements strict **Time Series Split** and feature shifting to ensure realistic backtesting.
*   **📊 Technical Analysis:** Engineers features like **RSI**, **MACD**, and **Bollinger Bands**.
*   **📉 Backtesting Engine:** Simulates a "Long Only" strategy with realistic constraints (/day investment).
*   **🖥️ Interactive Dashboard:** A **Streamlit** app to visualize PnL, explore data, and simulate investments.

---

## 🛠️ Tech Stack

*   **Core:** `Python`, `Pandas`, `NumPy`
*   **ML:** `Scikit-Learn`
*   **Finance:** `Ta` (Technical Analysis Library)
*   **Visualization:** `Matplotlib`, `Plotly`, `Streamlit`

---

## 📂 Project Structure

```bash
project
├── 📂 data/               # 💾 Input CSVs and processed datasets
├── �� results/            # 📊 Outputs (plots, metrics, signals)
│   ├── cross-validation/  # CV metrics and plots
│   ├── selected-model/    # Saved models (.pkl) and signals
│   └── strategy/          # Backtest reports and PnL charts
├── 📂 scripts/            # 🐍 Python pipeline scripts
│   ├── features_engineering.py  # Step 1: Data Processing
│   ├── gridsearch.py            # Step 2: Cross-Validation
│   ├── model_selection.py       # Step 3: Model Training
│   ├── create_signal.py         # Step 4: Signal Generation
│   └── strategy.py              # Step 5: Backtesting
├── main.py                # ⚡ Orchestrator script
├── app.py                 # 🌐 Streamlit Dashboard
└── requirements.txt       # 📦 Dependencies
```

---

## ⚡ Getting Started

### 1. Environment Setup
It is recommended to use a virtual environment to ensure a clean workspace.

```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate it
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Setup Jupyter Kernel (for Notebooks)
pip install ipykernel
python -m ipykernel install --user --name=sp500-env --display-name "Python (S&P 500 Strategy)"
```

### 2. Run the Pipeline
You can run the entire machine learning and backtesting pipeline with a single command:

```bash
python main.py
```
*This will process data, train the model, generate signals, and run the backtest.*

### 3. Launch the Dashboard
Explore the results interactively:

```bash
streamlit run app.py
```

### 4. Run the Notebooks
Perform Exploratory Data Analysis (EDA):
1. Open `notebook/eda.ipynb`.
2. Click **Select Kernel** (top right).
3. Select **Python (S&P 500 Strategy)**.
4. Run the cells.

---

## 🔬 Methodology

### 1. Data Processing
*   **Target:** We predict the sign of the return from Day D+1 to D+2 ().
*   **Features:** Technical indicators (RSI, MACD, BB) calculated using data up to Day D.
*   **Leakage Control:** Strict separation of features (Day D) and target (Day D+2) to prevent look-ahead bias.

### 2. Model Validation
*   **Cross-Validation:** We use a custom **Time Series Split** (10 folds) to respect the temporal order of data.
*   **Training:** The first fold ensures at least **2 years** of history before testing begins.

### 3. Strategy
*   **Logic:** If the model predicts "UP" with >50% probability, we buy.
*   **Weighting:** Equal weighting across all selected stocks.
*   **Benchmark:** Performance is compared directly against the S&P 500 index.

---

## 📈 Results Snapshot

| Metric | Training Period (Pre-2017) | Testing Period (2017+) |
| :--- | :---: | :---: |
| **Total Return** | ~60% | ~14.5% |
| **Strategy** | Long Only | Long Only |

*Check  for the detailed performance report.*

---

## 📜 License
This project is for educational purposes.
