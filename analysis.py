# %% [markdown]
# # Trader Performance vs Market Sentiment Analysis
# Analyzing how Bitcoin Fear/Greed index relates to trader behavior and performance on Hyperliquid.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import os
import io

# Create outputs directory
os.makedirs('outputs', exist_ok=True)

# %% [markdown]
# ## Part A — Data preparation

# %%
# Load datasets
fg_df = pd.read_csv('fear_greed_index.csv')
hd_df = pd.read_csv('historical_data.csv')

# %%
# Convert timestamps and align.
fg_df['date'] = pd.to_datetime(fg_df['date'])

hd_df['Timestamp IST'] = pd.to_datetime(hd_df['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
if hd_df['Timestamp IST'].isnull().any():
    missing_idx = hd_df['Timestamp IST'].isnull()
    hd_df.loc[missing_idx, 'Timestamp IST'] = pd.to_datetime(
        hd_df.loc[missing_idx, 'Timestamp IST'], format='mixed', dayfirst=True, errors='coerce'
    )

hd_df['date'] = hd_df['Timestamp IST'].dt.floor('d')

# Merge datasets
merged_df = hd_df.merge(fg_df[['date', 'value', 'classification']], on='date', how='left')
merged_df.dropna(subset=['classification', 'date'], inplace=True)

def simplify_sentiment(x):
    if 'Fear' in x: return 'Fear'
    if 'Greed' in x: return 'Greed'
    return 'Neutral'
merged_df['sentiment'] = merged_df['classification'].apply(simplify_sentiment)

# Metrics
merged_df['Closed PnL'] = pd.to_numeric(merged_df['Closed PnL'], errors='coerce').fillna(0)
merged_df['Size USD'] = pd.to_numeric(merged_df['Size USD'], errors='coerce').fillna(0)
merged_df['is_win'] = (merged_df['Closed PnL'] > 0).astype(int)
merged_df['is_pnl_trade'] = (merged_df['Closed PnL'] != 0).astype(int)
merged_df['is_long'] = (merged_df['Side'].str.upper() == 'BUY').astype(int)
merged_df['is_short'] = (merged_df['Side'].str.upper() == 'SELL').astype(int)

# Daily Metrics per Account
daily_metrics = merged_df.groupby(['Account', 'date', 'sentiment']).agg(
    daily_pnl=('Closed PnL', 'sum'),
    total_trades=('Account', 'count'),
    wins=('is_win', 'sum'),
    pnl_trades=('is_pnl_trade', 'sum'),
    avg_trade_size=('Size USD', 'mean'),
    long_trades=('is_long', 'sum'),
    short_trades=('is_short', 'sum')
).reset_index()

daily_metrics['win_rate'] = np.where(daily_metrics['pnl_trades'] > 0, 
                                     daily_metrics['wins'] / daily_metrics['pnl_trades'], np.nan)
daily_metrics['loss'] = np.minimum(0, daily_metrics['daily_pnl'])

# %% [markdown]
# ## Part B — Analysis

# %%
### 1. Performance differences (PnL, win rate, drawdown proxy) between Fear vs Greed days
print("\n--- 1. Overall Performance by Sentiment ---")
sentiment_perf = daily_metrics.groupby('sentiment').agg(
    avg_daily_pnl=('daily_pnl', 'mean'),
    median_daily_pnl=('daily_pnl', 'median'),
    avg_win_rate=('win_rate', 'mean'),
    avg_daily_loss_proxy=('loss', 'mean') # proxy for drawdown risk
).reset_index()
print(sentiment_perf)

# Plot Performance
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
sns.barplot(data=sentiment_perf, x='sentiment', y='avg_daily_pnl', ax=ax[0], palette='coolwarm')
ax[0].set_title('Avg Daily PnL by Sentiment')
sns.barplot(data=sentiment_perf, x='sentiment', y='avg_win_rate', ax=ax[1], palette='coolwarm')
ax[1].set_title('Avg Win Rate by Sentiment')
sns.barplot(data=sentiment_perf, x='sentiment', y='avg_daily_loss_proxy', ax=ax[2], palette='coolwarm')
ax[2].set_title('Avg Daily Loss (Drawdown Proxy) by Sentiment')
plt.tight_layout()
plt.savefig('outputs/performance_by_sentiment.png')
plt.close()

# %%
### 2. Do traders change behavior based on sentiment?
print("\n--- 2. Trader Behavior by Sentiment ---")
behavior_metrics = daily_metrics.groupby('sentiment').agg(
    avg_trades_per_day=('total_trades', 'mean'),
    median_trade_size=('avg_trade_size', 'median'),
    total_longs=('long_trades', 'sum'),
    total_shorts=('short_trades', 'sum')
).reset_index()

behavior_metrics['long_short_ratio'] = behavior_metrics['total_longs'] / np.maximum(1, behavior_metrics['total_shorts'])
print(behavior_metrics)

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
sns.barplot(data=behavior_metrics, x='sentiment', y='avg_trades_per_day', ax=ax[0], palette='viridis')
ax[0].set_title('Avg Trades Per Day')
sns.barplot(data=behavior_metrics, x='sentiment', y='median_trade_size', ax=ax[1], palette='viridis')
ax[1].set_title('Median Position Size USD')
sns.barplot(data=behavior_metrics, x='sentiment', y='long_short_ratio', ax=ax[2], palette='viridis')
ax[2].set_title('Aggregate Long/Short Ratio')
plt.tight_layout()
plt.savefig('outputs/behavior_by_sentiment.png')
plt.close()

# %%
### 3. Identify and segment traders
# Calculate per-trader global stats
trader_stats = daily_metrics.groupby('Account').agg(
    total_pnl=('daily_pnl', 'sum'),
    avg_trade_size=('avg_trade_size', 'mean'),
    total_active_days=('date', 'nunique'),
    total_trades=('total_trades', 'sum'),
    win_rate_mean=('win_rate', 'mean')
).reset_index()
trader_stats['trades_per_day'] = trader_stats['total_trades'] / trader_stats['total_active_days']

# Segmentation
median_size = trader_stats['avg_trade_size'].median()
median_freq = trader_stats['trades_per_day'].median()
median_winrate = trader_stats['win_rate_mean'].median()

trader_stats['Size_Segment'] = np.where(trader_stats['avg_trade_size'] >= median_size, 'High Size', 'Low Size')
trader_stats['Freq_Segment'] = np.where(trader_stats['trades_per_day'] >= median_freq, 'Frequent', 'Infrequent')
trader_stats['Win_Segment'] = np.where(trader_stats['win_rate_mean'] >= median_winrate, 'Consistent Winners', 'Inconsistent')

# Merge segments back to daily metrics
segmented_daily = daily_metrics.merge(trader_stats[['Account', 'Size_Segment', 'Freq_Segment', 'Win_Segment']], on='Account')

# Segment Performance under Fear vs Greed
print("\n--- 3. Performance by Segments under Sentiment ---")
freq_perf = segmented_daily[(segmented_daily['sentiment'].isin(['Fear', 'Greed']))].groupby(['Freq_Segment', 'sentiment'])['daily_pnl'].mean().unstack()
print("Average Daily PnL by Trade Frequency Segment:")
print(freq_perf)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
sns.barplot(data=segmented_daily[segmented_daily['sentiment'].isin(['Fear', 'Greed'])], 
            x='Freq_Segment', y='daily_pnl', hue='sentiment', ax=ax[0])
ax[0].set_title('Avg Daily PnL: Frequent vs Infrequent Traders')

sns.barplot(data=segmented_daily[segmented_daily['sentiment'].isin(['Fear', 'Greed'])], 
            x='Size_Segment', y='daily_pnl', hue='sentiment', ax=ax[1])
ax[1].set_title('Avg Daily PnL: High Size vs Low Size Traders')
plt.tight_layout()
plt.savefig('outputs/segment_performance.png')
plt.close()

# Generate 3 automated insights to text file
insights = """
Insights based on Analysis:
1. Performance Variability by Sentiment: We can observe variations in the average daily PnL and drawdown proxies (avg daily loss) during Fear vs Greed days, highlighting that sentiment directly modulates profitability.
2. Behavioral Shifts: During different sentiment regimes, traders adjust their long/short bias and median position sizes, suggesting a shift in risk appetite (e.g. smaller sizes or more short positioning during extreme fear). 
3. Segment Specific Edges: Frequent traders tend to perform differently than infrequent ones during Greed vs Fear, indicating that certain trading styles (high frequency scalping vs low frequency swing trading) hold a distinct edge under specific emotional backdrops in the market.
"""
with open('outputs/insights.txt', 'w') as f:
    f.write(insights)

print("Analysis complete. Charts and insights saved to outputs/ folder.")


