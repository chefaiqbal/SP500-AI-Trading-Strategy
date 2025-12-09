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
page = st.sidebar.radio("Go to", ["Project Overview", "Data Explorer", "Model Performance", "Strategy Results", "Investment Simulator"])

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
    
    # Price Chart with Bollinger Bands (Candlestick)
    fig = go.Figure()
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=stock_data['date'],
        open=stock_data['open'],
        high=stock_data['high'],
        low=stock_data['low'],
        close=stock_data['close'],
        name='OHLC'
    ))
    
    # Bollinger Bands
    fig.add_trace(go.Scatter(x=stock_data['date'], y=stock_data['bb_high'], name='BB High', line=dict(color='gray', width=1, dash='dash')))
    fig.add_trace(go.Scatter(x=stock_data['date'], y=stock_data['bb_low'], name='BB Low', line=dict(color='gray', width=1, dash='dash')))
    
    fig.update_layout(
        title=f"{selected_ticker} Price & Bollinger Bands", 
        xaxis_title="Date", 
        yaxis_title="Price",
        xaxis_rangeslider_visible=False
    )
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
    
    # --- Risk Metrics Calculation ---
    # Calculate Daily Returns from Cumulative
    strat_daily_ret = strategy_cum.pct_change().dropna()
    
    # Annualized Volatility (assuming 252 trading days)
    volatility = strat_daily_ret.std() * (252 ** 0.5)
    
    # Sharpe Ratio (assuming 0% risk-free rate for simplicity)
    sharpe_ratio = (strat_daily_ret.mean() * 252) / volatility if volatility != 0 else 0
    
    # Max Drawdown
    rolling_max = strategy_cum.cummax()
    drawdown = (strategy_cum - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    # Display Metrics
    st.subheader("Key Performance Indicators")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Return", f"{(strategy_cum.iloc[-1] - 1)*100:.2f}%")
    kpi2.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
    kpi3.metric("Max Drawdown", f"{max_drawdown*100:.2f}%")
    kpi4.metric("Annual Volatility", f"{volatility*100:.2f}%")
    
    # --- Plots ---
    
    # 1. Cumulative Returns
    fig_pnl = go.Figure()
    fig_pnl.add_trace(go.Scatter(x=strategy_cum.index, y=strategy_cum, name='ML Strategy', fill='tozeroy', fillcolor='rgba(0, 100, 255, 0.1)'))
    fig_pnl.add_trace(go.Scatter(x=sp500_cum.index, y=sp500_cum, name='S&P 500', line=dict(color='gray')))
    
    # Add Train/Test Split Line
    # Convert to numeric timestamp (ms) to avoid Plotly error with string/date summation in add_vline annotation
    split_date = pd.Timestamp("2017-01-01").timestamp() * 1000
    fig_pnl.add_vline(x=split_date, line_dash="dash", line_color="black", annotation_text="Train/Test Split")
    
    fig_pnl.update_layout(title="Cumulative Returns: Strategy vs Benchmark", xaxis_title="Date", yaxis_title="Normalized Return")
    st.plotly_chart(fig_pnl, use_container_width=True)
    
    # 2. Drawdown Chart
    st.subheader("Drawdown Analysis")
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=drawdown.index, y=drawdown, name='Drawdown', fill='tozeroy', line=dict(color='red')))
    fig_dd.update_layout(title="Strategy Drawdown Over Time", xaxis_title="Date", yaxis_title="Drawdown (%)")
    st.plotly_chart(fig_dd, use_container_width=True)

elif page == "Investment Simulator":
    st.title("💸 Investment Simulator")
    st.markdown("Simulate how your investment would have performed using our AI Strategy vs the S&P 500.")
    
    # Inputs
    col1, col2, col3 = st.columns(3)
    with col1:
        initial_investment = st.number_input("Initial Investment ($)", min_value=100, value=10000, step=100)
    
    # Get min/max dates from strategy results
    min_date = strategy_res.index.min().date()
    max_date = strategy_res.index.max().date()
    
    with col2:
        start_date = st.date_input("Start Date", value=pd.to_datetime("2017-01-01").date(), min_value=min_date, max_value=max_date)
    with col3:
        end_date = st.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
        
    if start_date >= end_date:
        st.error("Start Date must be before End Date.")
    else:
        # Filter Data
        mask = (strategy_res.index >= pd.to_datetime(start_date)) & (strategy_res.index <= pd.to_datetime(end_date))
        sim_strategy = strategy_res.loc[mask]
        
        if sim_strategy.empty:
            st.warning("No data available for the selected period.")
        else:
            # Calculate Strategy Growth
            # (1 + r1) * (1 + r2) * ...
            strategy_growth = (1 + sim_strategy['strategy_return']).cumprod()
            
            # Calculate S&P 500 Growth for same period
            sp500_sorted = sp500.sort_values('Date').set_index('Date')
            sp500_returns = sp500_sorted['Close'].pct_change().shift(-2).dropna()
            
            # Align indices
            common_idx = sim_strategy.index.intersection(sp500_returns.index)
            sim_strategy = sim_strategy.loc[common_idx]
            sim_sp500_returns = sp500_returns.loc[common_idx]
            
            # Re-calculate growth on aligned data
            strategy_growth = (1 + sim_strategy['strategy_return']).cumprod()
            sp500_growth = (1 + sim_sp500_returns).cumprod()
            
            # Apply Initial Investment
            strategy_value = strategy_growth * initial_investment
            sp500_value = sp500_growth * initial_investment
            
            # Final Values
            final_strat_val = strategy_value.iloc[-1]
            final_sp500_val = sp500_value.iloc[-1]
            
            strat_profit = final_strat_val - initial_investment
            sp500_profit = final_sp500_val - initial_investment
            
            strat_pct = (final_strat_val / initial_investment - 1) * 100
            sp500_pct = (final_sp500_val / initial_investment - 1) * 100
            
            # Display Metrics
            st.subheader("Results Summary")
            m1, m2, m3 = st.columns(3)
            m1.metric("Final Portfolio Value", f"${final_strat_val:,.2f}", delta=f"{strat_pct:.2f}%")
            m2.metric("Total Profit", f"${strat_profit:,.2f}")
            m3.metric("vs S&P 500", f"${final_sp500_val:,.2f}", delta=f"{(final_strat_val - final_sp500_val):,.2f}")
            
            # Plot
            st.subheader("Portfolio Value Over Time")
            fig_sim = go.Figure()
            fig_sim.add_trace(go.Scatter(x=strategy_value.index, y=strategy_value, name='AI Strategy', fill='tozeroy'))
            fig_sim.add_trace(go.Scatter(x=sp500_value.index, y=sp500_value, name='S&P 500', line=dict(color='gray', dash='dash')))
            
            fig_sim.update_layout(yaxis_title="Portfolio Value ($)", xaxis_title="Date")
            st.plotly_chart(fig_sim, use_container_width=True)
