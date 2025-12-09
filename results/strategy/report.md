# Strategy Report

## 1. Features Used
- RSI (14 days)
- MACD (12, 26, 9)
- Bollinger Bands (20 days, 2 std dev)

## 2. Model Pipeline
- **Model:** Random Forest Classifier (n_estimators=100, max_depth=5)
- **Cross-Validation:** Time Series Split (10 folds)

## 3. Strategy Performance

### Train Set (Pre-2017)
- **Total Return:** 12.84%
- **Max Drawdown:** -16.66%

### Test Set (2017+)
- **Total Return:** 14.56%
- **Max Drawdown:** -7.46%

![Strategy PnL](strategy.png)
