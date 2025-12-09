# SP500 Strategies

This project implements a machine learning-based trading strategy to outperform the S&P 500 index.

## Project Structure
```
project
├── data/               # Input CSVs and processed features
├── results/            # Outputs (plots, metrics, signals)
├── scripts/            # Python scripts for the pipeline
│   ├── features_engineering.py  # Step 1: Process data
│   ├── gridsearch.py            # Step 2: Cross-Validation & Metrics
│   ├── model_selection.py       # Step 3: Train Final Model
│   ├── create_signal.py         # Step 4: Generate Test Signal
│   └── strategy.py              # Step 5: Backtest Strategy
└── requirements.txt    # Python dependencies
```

## How to Run

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Pipeline (Step-by-Step):**

    *   **Step 1: Feature Engineering**
        Process the raw data, calculate indicators (RSI, MACD, BB), and create the target.
        ```bash
        python scripts/features_engineering.py
        ```

    *   **Step 2: Cross-Validation (Grid Search)**
        Run the custom Time Series Split (ensuring >2 years history for the first fold), calculate metrics, and generate plots.
        ```bash
        python scripts/gridsearch.py
        ```
        *Outputs: `results/cross-validation/Time_series_split.png`, `metric_train.png`, `ml_metrics_train.csv`*

    *   **Step 3: Model Selection**
        Train the final Random Forest model on the entire training set (Pre-2017).
        ```bash
        python scripts/model_selection.py
        ```
        *Outputs: `results/selected-model/selected_model.pkl`*

    *   **Step 4: Create Signal**
        Generate predictions for the Test set (2017+).
        ```bash
        python scripts/create_signal.py
        ```
        *Outputs: `results/selected-model/ml_signal_test.csv`*

    *   **Step 5: Strategy Backtest**
        Simulate the "Long Only" strategy and compare PnL vs S&P 500.
        ```bash
        python scripts/strategy.py
        ```
        *Outputs: `results/strategy/strategy.png`, `report.md`*

3.  **Visualize Results (Dashboard):**
    Run the interactive Streamlit dashboard to explore the data and results.
    ```bash
    streamlit run app.py
    ```

## Methodology
*   **Model:** Random Forest Classifier.
*   **Validation:** Custom Time Series Split (10 folds, min 2 years train).
*   **Strategy:** Long Only (Buy if Probability > 50%).
*   **Leakage Prevention:** Target is `sign(return(D+1, D+2))`. Features are shifted to ensure only Day D info is used.
