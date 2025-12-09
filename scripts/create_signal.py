import pandas as pd
import numpy as np
import pickle
import os

# Define paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
INPUT_FILE = os.path.join(DATA_DIR, 'processed_features.csv')
SELECTED_MODEL_DIR = os.path.join(RESULTS_DIR, 'selected-model')

def load_processed_data(filepath):
    print(f"Loading processed data from {filepath}...")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index(['date', 'Name'])
    return df

def main():
    # 1. Load Data
    df = load_processed_data(INPUT_FILE)
    
    # 2. Select Test Data (2017+)
    test_mask = df.index.get_level_values('date') >= '2017-01-01'
    X = df.drop(columns=['target', 'target_return', 'return'])
    
    X_test = X[test_mask]
    print(f"Generating signal for Test set ({X_test.shape[0]} rows)...")
    
    # 3. Load Model
    model_path = os.path.join(SELECTED_MODEL_DIR, 'selected_model.pkl')
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not found. Run model_selection.py first.")
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    # 4. Predict
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 5. Save Signal
    test_signal = pd.Series(y_test_pred_proba, index=X_test.index, name='signal')
    test_signal.to_csv(os.path.join(SELECTED_MODEL_DIR, 'ml_signal_test.csv'))
    
    print("Signal generation complete.")

if __name__ == "__main__":
    main()
