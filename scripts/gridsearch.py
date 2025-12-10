import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Define paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
INPUT_FILE = os.path.join(DATA_DIR, 'processed_features.csv')
CV_RESULTS_DIR = os.path.join(RESULTS_DIR, 'cross-validation')
SELECTED_MODEL_DIR = os.path.join(RESULTS_DIR, 'selected-model')

# Ensure directories exist
os.makedirs(CV_RESULTS_DIR, exist_ok=True)
os.makedirs(SELECTED_MODEL_DIR, exist_ok=True)

def load_processed_data(filepath):
    print(f"Loading processed data from {filepath}...")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index(['date', 'Name'])
    return df

def custom_time_series_split(dates, n_splits=10, min_train_years=2):
    """
    Custom Time Series Split generator.
    Ensures the first training fold has at least 'min_train_years' of history.
    """
    unique_dates = np.sort(dates.unique())
    n_dates = len(unique_dates)
    
    # Calculate index for min_train_years
    # Assuming daily data, ~252 trading days per year
    min_train_indices = min_train_years * 252
    
    if min_train_indices >= n_dates:
        raise ValueError("Not enough data for the requested minimum training history.")
    
    # The remaining data after the initial training period is split into n_splits test sets
    test_size = (n_dates - min_train_indices) // n_splits
    
    for i in range(n_splits):
        train_end_idx = min_train_indices + i * test_size
        test_end_idx = train_end_idx + test_size
        
        # Ensure we don't go out of bounds on the last split
        if i == n_splits - 1:
            test_end_idx = n_dates
            
        train_dates = unique_dates[:train_end_idx]
        test_dates = unique_dates[train_end_idx:test_end_idx]
        
        yield train_dates, test_dates

def plot_cv_indices(cv_splits, n_splits, filename):
    """Create a plot of the cross-validation indices."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for ii, (train_dates, test_dates) in enumerate(cv_splits):
        # We plot bars for train and test periods
        # Since we have dates, we can just plot lines or bars representing the range
        
        # Train
        ax.plot([min(train_dates), max(train_dates)], [ii, ii], c='blue', lw=5, label='Training set' if ii == 0 else "")
        # Test
        ax.plot([min(test_dates), max(test_dates)], [ii, ii], c='red', lw=5, label='Test set' if ii == 0 else "")

    ax.set(title='Time Series Split Cross-Validation', xlabel='Date', ylabel='Fold', yticks=range(n_splits))
    ax.legend(loc='best')
    plt.tight_layout()
    plt.savefig(filename)
    print(f"CV Plot saved to {filename}")

def plot_metrics(metrics_df, filename):
    """Plot metrics per fold (Train vs Validation)."""
    plt.figure(figsize=(12, 6))
    
    # Separate Train and Validation
    train_metrics = metrics_df[metrics_df['set'] == 'train']
    val_metrics = metrics_df[metrics_df['set'] == 'validation']
    
    # Set width of bar
    barWidth = 0.35
    
    # Set position of bar on X axis
    r1 = np.arange(len(train_metrics))
    r2 = [x + barWidth for x in r1]
    
    # Make the plot
    plt.bar(r1, train_metrics['AUC'], color='#d9d9d9', width=barWidth, edgecolor='white', label='Train AUC')
    plt.bar(r2, val_metrics['AUC'], color='#7f6d5f', width=barWidth, edgecolor='white', label='Validation AUC')
    
    # Add xticks on the middle of the group bars
    plt.xlabel('Fold', fontweight='bold')
    plt.xticks([r + barWidth/2 for r in range(len(train_metrics))], train_metrics['fold'])
    
    plt.ylabel('AUC')
    plt.title('AUC Score per Fold (Train vs Validation)')
    plt.axhline(y=0.5, color='r', linestyle='--', label='Random Guess (0.5)')
    
    # Adjust Y-axis to show detail (Train is usually high, Val is around 0.5)
    # We'll let it auto-scale but ensure 0.5 is visible
    plt.ylim(0.4, 1.05)
    
    plt.legend()
    plt.savefig(filename)
    print(f"Metric Plot saved to {filename}")

def main():
    df = load_processed_data(INPUT_FILE)
    
    # 1. Split Train (Pre-2017)
    train_mask = df.index.get_level_values('date') < '2017-01-01'
    X = df.drop(columns=['target', 'target_return', 'return'])
    y = df['target']
    y = (y == 1).astype(int) # Binary target
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    
    print(f"Training Data: {X_train.shape}")
    
    # 2. Custom Cross-Validation
    dates = X_train.index.get_level_values('date')
    n_splits = 10
    cv_gen = custom_time_series_split(dates, n_splits=n_splits, min_train_years=2)
    
    # Store splits for plotting
    cv_splits_for_plot = []
    
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    
    metrics = []
    feature_importances = []
    
    # To store the "Signal" (predictions) for the training set
    train_signal = pd.Series(index=X_train.index, dtype=float)
    train_signal[:] = np.nan
    
    print("Starting Cross-Validation...")
    
    # We need to iterate through the generator
    # Since we need to access data by date, it's slightly different from sklearn's index-based split
    
    fold = 0
    # Re-create generator for the loop
    cv_gen = custom_time_series_split(dates, n_splits=n_splits, min_train_years=2)
    
    for train_dates, test_dates in cv_gen:
        fold += 1
        cv_splits_for_plot.append((train_dates, test_dates))
        
        # Select data based on dates
        X_fold_train = X_train[X_train.index.get_level_values('date').isin(train_dates)]
        y_fold_train = y_train[y_train.index.get_level_values('date').isin(train_dates)]
        
        X_fold_val = X_train[X_train.index.get_level_values('date').isin(test_dates)]
        y_fold_val = y_train[y_train.index.get_level_values('date').isin(test_dates)]
        
        # Train
        model.fit(X_fold_train, y_fold_train)
        
        # Predict on Validation
        y_pred_proba_val = model.predict_proba(X_fold_val)[:, 1]
        
        # Predict on Train (for metrics only)
        y_pred_proba_train = model.predict_proba(X_fold_train)[:, 1]
        
        # Store predictions (Validation only for signal)
        # We need to align carefully. 
        # X_fold_val.index is (date, ticker). train_signal has the same index.
        train_signal.loc[X_fold_val.index] = y_pred_proba_val
        
        # Metrics - Validation
        auc_val = roc_auc_score(y_fold_val, y_pred_proba_val)
        acc_val = accuracy_score(y_fold_val, (y_pred_proba_val > 0.5).astype(int))
        ll_val = log_loss(y_fold_val, y_pred_proba_val)
        
        # Metrics - Train
        auc_train = roc_auc_score(y_fold_train, y_pred_proba_train)
        acc_train = accuracy_score(y_fold_train, (y_pred_proba_train > 0.5).astype(int))
        ll_train = log_loss(y_fold_train, y_pred_proba_train)
        
        print(f"Fold {fold}: Val AUC={auc_val:.4f}, Train AUC={auc_train:.4f}")
        
        metrics.append({
            'fold': fold,
            'set': 'validation',
            'AUC': auc_val,
            'Accuracy': acc_val,
            'LogLoss': ll_val
        })
        
        metrics.append({
            'fold': fold,
            'set': 'train',
            'AUC': auc_train,
            'Accuracy': acc_train,
            'LogLoss': ll_train
        })
        
        # Feature Importance
        fi = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        fi['fold'] = fold
        feature_importances.append(fi.head(10))
        
    # 3. Save Results
    
    # Save Metrics
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(os.path.join(CV_RESULTS_DIR, 'ml_metrics_train.csv'), index=False)
    
    # Save Feature Importance
    fi_df = pd.concat(feature_importances)
    fi_df.to_csv(os.path.join(CV_RESULTS_DIR, 'top_10_feature_importance.csv'), index=False)
    
    # Save Signal (Train)
    train_signal.dropna().to_csv(os.path.join(SELECTED_MODEL_DIR, 'ml_signal_train.csv'))
    
    # 4. Generate Plots
    plot_cv_indices(cv_splits_for_plot, n_splits, os.path.join(CV_RESULTS_DIR, 'Time_series_split.png'))
    plot_metrics(metrics_df, os.path.join(CV_RESULTS_DIR, 'metric_train.png'))
    
    print("Grid Search / CV complete.")

if __name__ == "__main__":
    main()
