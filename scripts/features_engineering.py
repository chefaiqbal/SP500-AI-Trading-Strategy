import pandas as pd
import numpy as np
import ta
import os

# Define paths
DATA_DIR = 'data'
INPUT_FILE = os.path.join(DATA_DIR, 'all_stocks_5yr.csv')
OUTPUT_FILE = os.path.join(DATA_DIR, 'processed_features.csv')

def load_data(filepath):
    """
    Load the dataset and perform basic cleaning.
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort by date and ticker to ensure correct shifting later
    df = df.sort_values(by=['Name', 'date'])
    
    return df

def compute_technical_indicators(df):
    """
    Compute RSI, MACD, and Bollinger Bands for each stock.
    """
    print("Computing technical indicators...")
    
    # We need to group by 'Name' (Ticker) so indicators are calculated per stock
    # We will apply a function to each group
    
    # Initialize lists to hold results
    processed_dfs = []
    
    for ticker, group in df.groupby('Name'):
        group = group.copy()
        
        # Ensure data is sorted by date
        group = group.sort_values('date')
        
        # 1. RSI (Relative Strength Index)
        # Using a 14-day window (standard)
        indicator_rsi = ta.momentum.RSIIndicator(close=group['close'], window=14)
        group['rsi'] = indicator_rsi.rsi()
        
        # 2. MACD (Moving Average Convergence Divergence)
        indicator_macd = ta.trend.MACD(close=group['close'])
        group['macd'] = indicator_macd.macd()
        group['macd_signal'] = indicator_macd.macd_signal()
        group['macd_diff'] = indicator_macd.macd_diff()
        
        # 3. Bollinger Bands
        indicator_bb = ta.volatility.BollingerBands(close=group['close'], window=20, window_dev=2)
        group['bb_high'] = indicator_bb.bollinger_hband()
        group['bb_low'] = indicator_bb.bollinger_lband()
        group['bb_width'] = indicator_bb.bollinger_wband()
        
        processed_dfs.append(group)
        
    return pd.concat(processed_dfs)

def create_target_and_shift(df):
    """
    Create the target variable and shift features to prevent leakage.
    Target: sign(return(D+1, D+2))
    
    We want to predict the direction of the return between Day D+1 and Day D+2
    using information available up to Day D.
    """
    print("Creating target and handling leakage...")
    
    processed_dfs = []
    
    for ticker, group in df.groupby('Name'):
        group = group.copy()
        group = group.sort_values('date')
        
        # Calculate Daily Returns: (Price_t - Price_{t-1}) / Price_{t-1}
        # This is the return achieved AT time t.
        group['return'] = group['close'].pct_change()
        
        # We want the return from D+1 to D+2.
        # In our 'return' column:
        # Row D+1 contains return(D, D+1)
        # Row D+2 contains return(D+1, D+2)
        
        # So, for Row D, we want the value that is currently in Row D+2.
        # We shift the 'return' column BACKWARDS by 2 periods.
        group['target_return'] = group['return'].shift(-2)
        
        # The Target is the SIGN of this return
        # 1 if positive, -1 if negative (we can use 0 for flat, but sign usually gives -1, 0, 1)
        group['target'] = np.sign(group['target_return'])
        
        # Drop rows where target is NaN (the last 2 rows of each stock won't have a future target)
        group = group.dropna(subset=['target'])
        
        # IMPORTANT:
        # The features currently in Row D are calculated using Close(D).
        # The Target in Row D is now Return(D+1, D+2).
        # This aligns perfectly with the requirement:
        # "Features on Day D: Must only use information available up to Day D 23:59pm."
        # "Target on Day D: sign(return(D+1, D+2))"
        
        processed_dfs.append(group)
        
    return pd.concat(processed_dfs)

def main():
    # 1. Load Data
    df = load_data(INPUT_FILE)
    
    # 2. Feature Engineering
    df = compute_technical_indicators(df)
    
    # 3. Create Target
    df = create_target_and_shift(df)
    
    # 4. Clean up
    # Drop rows with NaN values created by indicators (e.g., RSI needs 14 days of history)
    df = df.dropna()
    
    # 5. Set MultiIndex
    df = df.set_index(['date', 'Name'])
    
    # 6. Save
    print(f"Saving processed data to {OUTPUT_FILE}...")
    print(f"Shape of processed data: {df.shape}")
    df.to_csv(OUTPUT_FILE)
    print("Done.")

if __name__ == "__main__":
    main()
