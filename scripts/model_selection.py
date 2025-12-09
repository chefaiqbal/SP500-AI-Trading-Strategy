import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
import pickle
import os
import matplotlib.pyplot as plt

# Define paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
INPUT_FILE = os.path.join(DATA_DIR, 'processed_features.csv')
SELECTED_MODEL_DIR = os.path.join(RESULTS_DIR, 'selected-model')
CV_RESULTS_DIR = os.path.join(RESULTS_DIR, 'cross-validation')

# Ensure directories exist
os.makedirs(SELECTED_MODEL_DIR, exist_ok=True)
os.makedirs(CV_RESULTS_DIR, exist_ok=True)

def load_processed_data(filepath):
    print(f"Loading processed data from {filepath}...")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index(['date', 'Name'])
    return df

def train_and_evaluate():
    df = load_processed_data(INPUT_FILE)
    
    # 1. Split Train (Pre-2017) and Test (2017+)
    # The project requirement: "Test set must start from 2017"
    train_mask = df.index.get_level_values('date') < '2017-01-01'
    test_mask = df.index.get_level_values('date') >= '2017-01-01'
    
    X = df.drop(columns=['target', 'target_return', 'return'])
    y = df['target']
    
    # We map target -1 to 0 for binary classification (sklearn expects 0/1)
    # 1 = Price Increase, 0 = Price Decrease/Flat
    y = (y == 1).astype(int)
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    
    # We will save X_test/y_test for the final strategy backtest, 
    # but for Model Selection, we ONLY look at X_train.
    
    print(f"Training Data: {X_train.shape}")
    
    # 2. Time Series Split Cross-Validation
    # "Implements a cross validation with at least 10 folds"
    tscv = TimeSeriesSplit(n_splits=10)
    
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    
    metrics = []
    feature_importances = []
    
    # To store the "Signal" (predictions) for the training set
    # We need to align predictions with the index
    train_signal = pd.Series(index=X_train.index, dtype=float)
    train_signal[:] = np.nan
    
    print("Starting Cross-Validation...")
    
    fold = 0
    for train_index, val_index in tscv.split(X_train):
        fold += 1
        # Get the data for this fold
        # Note: TimeSeriesSplit returns integer indices, but our X_train is a DataFrame
        # We use .iloc to access by integer position
        X_fold_train, X_fold_val = X_train.iloc[train_index], X_train.iloc[val_index]
        y_fold_train, y_fold_val = y_train.iloc[train_index], y_train.iloc[val_index]
        
        # Train
        model.fit(X_fold_train, y_fold_train)
        
        # Predict (Probability of Class 1 - Up)
        y_pred_proba = model.predict_proba(X_fold_val)[:, 1]
        
        # Store predictions in our signal series
        # We use the index of the validation set to place the predictions correctly
        train_signal.iloc[val_index] = y_pred_proba
        
        # Calculate Metrics
        auc = roc_auc_score(y_fold_val, y_pred_proba)
        acc = accuracy_score(y_fold_val, (y_pred_proba > 0.5).astype(int))
        ll = log_loss(y_fold_val, y_pred_proba)
        
        print(f"Fold {fold}: AUC={auc:.4f}, Acc={acc:.4f}")
        
        metrics.append({
            'fold': fold,
            'AUC': auc,
            'Accuracy': acc,
            'LogLoss': ll
        })
        
        # Feature Importance
        fi = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        fi['fold'] = fold
        feature_importances.append(fi.head(10)) # Top 10
        
    # 3. Save Results
    
    # Save Metrics
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(CV_RESULTS_DIR, 'ml_metrics_train.csv'), index=False)
    
    # Save Feature Importance
    fi_df = pd.concat(feature_importances)
    fi_df.to_csv(os.path.join(CV_RESULTS_DIR, 'top_10_feature_importance.csv'), index=False)
    
    # Save the Signal (Predictions on Validation Sets)
    # This is the "Machine Learning Signal" for the training period
    train_signal.dropna().to_csv(os.path.join(SELECTED_MODEL_DIR, 'ml_signal_train.csv'))
    
    # 4. Retrain on FULL Train set and Save Model
    # Once we are happy with the CV performance, we train on the entire training history
    # to be ready for the Test set (2017+)
    print("Retraining on full training set...")
    model.fit(X_train, y_train)
    
    with open(os.path.join(SELECTED_MODEL_DIR, 'selected_model.pkl'), 'wb') as f:
        pickle.dump(model, f)
        
    with open(os.path.join(SELECTED_MODEL_DIR, 'selected_model.txt'), 'w') as f:
        f.write(str(model.get_params()))
        
    # 5. Generate Signal for Test Set (2017+)
    # Now we predict on the "future" (2017+) using the model trained on history
    print("Generating signal for Test set (2017+)...")
    X_test = X[test_mask]
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    
    test_signal = pd.Series(y_test_pred_proba, index=X_test.index, name='signal')
    test_signal.to_csv(os.path.join(SELECTED_MODEL_DIR, 'ml_signal_test.csv'))
    
    print("Model selection complete.")

if __name__ == "__main__":
    train_and_evaluate()
