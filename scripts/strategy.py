import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Define paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
SELECTED_MODEL_DIR = os.path.join(RESULTS_DIR, 'selected-model')
STRATEGY_DIR = os.path.join(RESULTS_DIR, 'strategy')
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, 'processed_features.csv')
SP500_FILE = os.path.join(DATA_DIR, 'HistoricalPrices.csv')

# Ensure directories exist
os.makedirs(STRATEGY_DIR, exist_ok=True)

def load_data():
    print("Loading data...")
    # Load processed features to get the actual returns
    df = pd.read_csv(PROCESSED_DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index(['date', 'Name'])
    
    # Load Signals
    train_signal = pd.read_csv(os.path.join(SELECTED_MODEL_DIR, 'ml_signal_train.csv'))
    test_signal = pd.read_csv(os.path.join(SELECTED_MODEL_DIR, 'ml_signal_test.csv'))
    
    # Fix Signal Indices
    train_signal['date'] = pd.to_datetime(train_signal['date'])
    train_signal = train_signal.set_index(['date', 'Name'])
    
    test_signal['date'] = pd.to_datetime(test_signal['date'])
    test_signal = test_signal.set_index(['date', 'Name'])
    
    # Combine signals
    # We rename the column '0' (from predict_proba) or 'signal' to 'signal_proba'
    train_signal.columns = ['signal_proba']
    test_signal.columns = ['signal_proba']
    
    full_signal = pd.concat([train_signal, test_signal])
    
    # Join Signal with Returns
    # We need the 'target_return' column from the processed data
    # Remember: target_return on Day D is the return from D+1 to D+2
    strategy_df = df[['target_return']].join(full_signal, how='inner')
    
    return strategy_df

def load_benchmark():
    print("Loading S&P 500 benchmark...")
    sp500 = pd.read_csv(SP500_FILE)
    
    # Clean column names (remove spaces)
    sp500.columns = sp500.columns.str.strip()
    
    sp500['Date'] = pd.to_datetime(sp500['Date'])
    sp500 = sp500.sort_values('Date')
    sp500 = sp500.set_index('Date')
    
    # Calculate Daily Return of SP500
    # We need to align this with our strategy return (D+1 to D+2)
    # Our strategy makes a decision on Day D to capture return(D+1, D+2).
    # So we should compare against SP500 return(D+1, D+2).
    sp500['return'] = sp500['Close'].pct_change()
    sp500['target_return'] = sp500['return'].shift(-2)
    
    return sp500[['target_return']].dropna()

def backtest_strategy(strategy_df):
    print("Backtesting strategy...")
    
    # 1. Generate Trading Signal (Binary)
    # Long Only: Buy if proba > 0.5
    strategy_df['position'] = (strategy_df['signal_proba'] > 0.5).astype(int)
    
    # 2. Weighting
    # "Invest $1 per day total"
    # We group by Date and count how many stocks we are buying
    daily_counts = strategy_df.groupby(level='date')['position'].sum()
    
    # Avoid division by zero
    daily_counts = daily_counts.replace(0, np.nan)
    
    # Calculate weight per stock: 1 / (number of stocks bought that day)
    # If we buy 0 stocks, weight is NaN (which is fine, position is 0)
    weights = 1.0 / daily_counts
    
    # Map weights back to the dataframe
    strategy_df['weight'] = strategy_df.index.get_level_values('date').map(weights)
    
    # 3. Calculate Strategy Return
    # Return = Position * Weight * Asset_Return
    strategy_df['strategy_return'] = strategy_df['position'] * strategy_df['weight'] * strategy_df['target_return']
    
    # Fill NaNs (days with no trades) with 0 return
    strategy_df['strategy_return'] = strategy_df['strategy_return'].fillna(0)
    
    # 4. Aggregate to Daily Portfolio Return
    portfolio_returns = strategy_df.groupby(level='date')['strategy_return'].sum()
    
    return portfolio_returns

def calculate_metrics(returns):
    # Cumulative Return (PnL)
    # We start with $1.
    cumulative_returns = (1 + returns).cumprod()
    
    # Max Drawdown
    rolling_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    return cumulative_returns, max_drawdown

def plot_results(strategy_cum_ret, benchmark_cum_ret, train_end_date='2017-01-01'):
    print("Plotting results...")
    
    plt.figure(figsize=(12, 6))
    
    # Align dates
    common_index = strategy_cum_ret.index.intersection(benchmark_cum_ret.index)
    strat = strategy_cum_ret.loc[common_index]
    bench = benchmark_cum_ret.loc[common_index]
    
    # Rebase to 1 at start of common period
    strat = strat / strat.iloc[0]
    bench = bench / bench.iloc[0]
    
    plt.plot(strat.index, strat, label='ML Strategy')
    plt.plot(bench.index, bench, label='S&P 500', alpha=0.7)
    
    # Add vertical line for Train/Test split
    plt.axvline(pd.to_datetime(train_end_date), color='k', linestyle='--', label='Train/Test Split')
    
    plt.title('Strategy PnL vs S&P 500')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (Normalized)')
    plt.legend()
    plt.grid(True)
    
    plt.savefig(os.path.join(STRATEGY_DIR, 'strategy.png'))
    print(f"Plot saved to {os.path.join(STRATEGY_DIR, 'strategy.png')}")

def generate_report(metrics_train, metrics_test):
    print("Generating report...")
    
    report_content = f"""# Strategy Report

## 1. Features Used
- RSI (14 days)
- MACD (12, 26, 9)
- Bollinger Bands (20 days, 2 std dev)

## 2. Model Pipeline
- **Model:** Random Forest Classifier (n_estimators=100, max_depth=5)
- **Cross-Validation:** Time Series Split (10 folds)

## 3. Strategy Performance

### Train Set (Pre-2017)
- **Total Return:** {(metrics_train['total_return'] - 1) * 100:.2f}%
- **Max Drawdown:** {metrics_train['max_drawdown'] * 100:.2f}%

### Test Set (2017+)
- **Total Return:** {(metrics_test['total_return'] - 1) * 100:.2f}%
- **Max Drawdown:** {metrics_test['max_drawdown'] * 100:.2f}%

![Strategy PnL](strategy.png)
"""
    
    with open(os.path.join(STRATEGY_DIR, 'report.md'), 'w') as f:
        f.write(report_content)
    print(f"Report saved to {os.path.join(STRATEGY_DIR, 'report.md')}")

def main():
    # 1. Load Data
    strategy_df = load_data()
    sp500_df = load_benchmark()
    
    # 2. Backtest
    portfolio_returns = backtest_strategy(strategy_df)
    
    # 3. Calculate Metrics
    # Split into Train and Test for reporting
    train_returns = portfolio_returns[portfolio_returns.index < '2017-01-01']
    test_returns = portfolio_returns[portfolio_returns.index >= '2017-01-01']
    
    cum_ret_train, max_dd_train = calculate_metrics(train_returns)
    cum_ret_test, max_dd_test = calculate_metrics(test_returns)
    
    # Full history for plotting
    cum_ret_full, _ = calculate_metrics(portfolio_returns)
    sp500_cum_ret, _ = calculate_metrics(sp500_df['target_return'])
    
    # 4. Plot
    plot_results(cum_ret_full, sp500_cum_ret)
    
    # 5. Report
    metrics_train = {'total_return': cum_ret_train.iloc[-1], 'max_drawdown': max_dd_train}
    metrics_test = {'total_return': cum_ret_test.iloc[-1], 'max_drawdown': max_dd_test}
    
    generate_report(metrics_train, metrics_test)
    
    # Save raw results
    portfolio_returns.to_csv(os.path.join(STRATEGY_DIR, 'results.csv'))

if __name__ == "__main__":
    main()
