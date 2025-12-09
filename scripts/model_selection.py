import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

# Define paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
INPUT_FILE = os.path.join(DATA_DIR, 'processed_features.csv')
SELECTED_MODEL_DIR = os.path.join(RESULTS_DIR, 'selected-model')

# Ensure directories exist
os.makedirs(SELECTED_MODEL_DIR, exist_ok=True)

def load_processed_data(filepath):
    print(f"Loading processed data from {filepath}...")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index(['date', 'Name'])
    return df

def main():
    df = load_processed_data(INPUT_FILE)
    
    # 1. Select Train Data (Pre-2017)
    train_mask = df.index.get_level_values('date') < '2017-01-01'
    X = df.drop(columns=['target', 'target_return', 'return'])
    y = df['target']
    y = (y == 1).astype(int)
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    
    print(f"Training final model on full history ({X_train.shape[0]} rows)...")
    
    # 2. Train Final Model
    # Using the parameters "selected" (hardcoded for now as we didn't do a real grid search)
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # 3. Save Model
    print("Saving model...")
    with open(os.path.join(SELECTED_MODEL_DIR, 'selected_model.pkl'), 'wb') as f:
        pickle.dump(model, f)
        
    with open(os.path.join(SELECTED_MODEL_DIR, 'selected_model.txt'), 'w') as f:
        f.write(str(model.get_params()))
        
    print("Model selection and saving complete.")

if __name__ == "__main__":
    main()
