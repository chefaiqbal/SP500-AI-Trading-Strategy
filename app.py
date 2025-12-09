import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# Set page config
st.set_page_config(page_title="SP500 Strategy Dashboard", layout="wide")

# Define paths
DATA_DIR = 'data'
RESULTS_DIR = 'results'
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, 'processed_features.csv')
STRATEGY_RESULTS_FILE = os.path.join(RESULTS_DIR, 'strategy', 'results.csv')
ML_METRICS_FILE = os.path.join(RESULTS_DIR, 'cross-validation', 'ml_metrics_train.csv')
FEATURE_IMPORTANCE_FILE = os.path.join(RESULTS_DIR, 'cross-validation', 'top_10_feature_importance.csv')
SP500_FILE = os.path.join(DATA_DIR, 'HistoricalPrices.csv')

@st.cache_data
def load_data():
    # Load processed features
    df = pd.read_csv(PROCESSED_DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    
    # Load Strategy Results
    strategy_res = pd.read_csv(STRATEGY_RESULTS_FILE)
    strategy_res['date'] = pd.to_datetime(strategy_res['date'])
    strategy_res = strategy_res.set_index('date')
    
    # Load ML Metrics
    ml_metrics = pd.read_csv(ML_METRICS_FILE)
    
    # Load Feature Importance
    feat_imp = pd.read_csv(FEATURE_IMPORTANCE_FILE)
    
    # Load SP500 for raw price comparison if needed
    sp500 = pd.read_csv(SP500_FILE)
    sp500.columns = sp500.columns.str.strip()
    sp500['Date'] = pd.to_datetime(sp500['Date'])
    
    return df, strategy_res, ml_metrics, feat_imp, sp500

try:
    df, strategy_res, ml_metrics, feat_imp, sp500 = load_data()
except FileNotFoundError:
    st.error("Data files not found. Please run the project scripts first.")
    st.stop()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Project Overview", "Data Explorer", "Model Performance", "Strategy Results"])

if page == "Project Overview":
    st.title("📈 S&P 500 AI Trading Strategy")
    
    st.markdown("""
    ### Goal
    Outperform the S&P 500 index using a Machine Learning model (Random Forest) trained on technical indicators.
    
    ### Methodology
    1.  **Data**: 5 years of stock data + S&P 500 index.
    2.  **Features**: RSI, MACD, Bollinger Bands.
    3.  **Model**: Random Forest Classifier predicting price direction (Up/Down) 2 days ahead.
    4.  **Strategy**: Long Only (Buy if Probability > 50%).
    
    ### Key Results (Snapshot)
    *   **Training Period (Pre-2017):** ~60% Return
    *   **Testing Period (2017+):** ~14.5% Return
    """)
    
    st.image(os.path.join(RESULTS_DIR, 'strategy', 'strategy.png'), caption="Strategy vs S&P 500 PnL")

elif page == "Data Explorer":
    st.title("🔍 Data Explorer")
    
    tickers = df['Name'].unique()
    selected_ticker = st.selectbox("Select a Stock", tickers)
    
    stock_data = df[df['Name'] == selected_ticker]
    
    st.subheader(f"Price & Indicators for {selected_ticker}")
    
    # Price Chart with Bollinger Bands
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=stock_data['date'], y=stock_data['close'], name='Close Price'))
    fig.add_trace(go.Scatter(x=stock_data['date'], y=stock_data['bb_high'], name='BB High', line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=stock_data['date'], y=stock_data['bb_low'], name='BB Low', line=dict(dash='dash')))
    fig.update_layout(title=f"{selected_ticker} Price & Bollinger Bands", xaxis_title="Date", yaxis_title="Price")
    st.plotly_chart(fig, use_container_width=True)
    
    # RSI Chart
    fig_rsi = px.line(stock_data, x='date', y='rsi', title=f"{selected_ticker} RSI")
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
    st.plotly_chart(fig_rsi, use_container_width=True)
    
    st.subheader("Raw Data")
    st.dataframe(stock_data.head())

elif page == "Model Performance":
    st.title("🤖 Model Performance")
    
    st.subheader("Cross-Validation Metrics (Training Set)")
    st.dataframe(ml_metrics)
    
    avg_auc = ml_metrics['AUC'].mean()
    st.metric("Average AUC", f"{avg_auc:.4f}")
    
    st.subheader("Feature Importance")
    # Aggregate feature importance across folds
    avg_feat_imp = feat_imp.groupby('feature')['importance'].mean().sort_values(ascending=False).reset_index()
    
    fig_imp = px.bar(avg_feat_imp, x='importance', y='feature', orientation='h', title="Average Feature Importance")
    st.plotly_chart(fig_imp, use_container_width=True)

elif page == "Strategy Results":
    st.title("💰 Strategy Results")
    
    # Calculate Cumulative Returns
    strategy_cum = (1 + strategy_res['strategy_return']).cumprod()
    
    # S&P 500 Cumulative Return (Approximate from raw data for comparison)
    sp500_sorted = sp500.sort_values('Date')
    sp500_sorted = sp500_sorted.set_index('Date')
    sp500_returns = sp500_sorted['Close'].pct_change().shift(-2).dropna() # Align with strategy target
    # Filter to match strategy dates
    common_idx = strategy_cum.index.intersection(sp500_returns.index)
    sp500_cum = (1 + sp500_returns.loc[common_idx]).cumprod()
    strategy_cum = strategy_cum.loc[common_idx]
    
    # Normalize to start at 1
    strategy_cum = strategy_cum / strategy_cum.iloc[0]
    sp500_cum = sp500_cum / sp500_cum.iloc[0]
    
    # Plot
    fig_pnl = go.Figure()
    fig_pnl.add_trace(go.Scatter(x=strategy_cum.index, y=strategy_cum, name='ML Strategy'))
    fig_pnl.add_trace(go.Scatter(x=sp500_cum.index, y=sp500_cum, name='S&P 500'))
    
    # Add Train/Test Split Line
    # Convert to numeric timestamp (ms) to avoid Plotly error with string/date summation in add_vline annotation
    split_date = pd.Timestamp("2017-01-01").timestamp() * 1000
    fig_pnl.add_vline(x=split_date, line_dash="dash", line_color="black", annotation_text="Train/Test Split")
    
    fig_pnl.update_layout(title="Cumulative Returns: Strategy vs Benchmark", xaxis_title="Date", yaxis_title="Normalized Return")
    st.plotly_chart(fig_pnl, use_container_width=True)
    
    st.subheader("Daily Returns")
    st.line_chart(strategy_res['strategy_return'])
