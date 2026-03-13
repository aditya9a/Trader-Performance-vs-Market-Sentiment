# Trader Performance vs Market Sentiment Analysis

## Setup & How to Run
1. Create a Python virtual environment: `python -m venv venv`
2. Activate the environment: `.\venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
3. Install dependencies: `pip install pandas numpy matplotlib seaborn jupyter`
4. Make sure `fear_greed_index.csv` and `historical_data.csv` are in the same directory.
5. Run the python script directly: `python analysis.py`
6. Alternatively, open `analysis.ipynb` in Jupyter Notebook and execute all cells. 
   - `jupyter notebook analysis.ipynb`

## Outputs
Outputs including performance charts and behavioral segmentations are automatically generated and saved to the `outputs/` directory. 
- `outputs/performance_by_sentiment.png`
- `outputs/behavior_by_sentiment.png`
- `outputs/segment_performance.png`

## Detailed Write-up

### Methodology
1. **Data Cleaning & Alignment**: Loaded both datasets, resolved parsing irregularities in `Timestamp IST` for the historical data, and truncated timestamps to a daily frequency (`YYYY-MM-DD`). Left-merged the sentiment index onto the historical data based on this date.
2. **Metrics Engineering**: Computed daily Profit and Loss (PnL), win rate, trade frequency, total active days, and a long/short ratio per trader per day. We also established a daily "drawdown proxy" which sums only negative PNL trades per day to estimate volatility of losses.
3. **Trader Segmentation**: Segmented traders into empirical buckets based on median thresholds for average trade size, trade frequency, and historical win rates (yielding 'High Size vs Low Size', 'Frequent vs Infrequent', and 'Consistent Winners vs Inconsistent').
4. **Behavioral Analysis**: Grouped all engineered metrics across broad sentiment categories (Fear vs Greed vs Neutral) to empirically evaluate shifts in behavioral risk appetite and relative profitability.

### Key Insights (Backed by Data)
1. **Risk Tolerance Contradicts Performance in Greed Regimes**: 
   - *Data*: On Greed days, median trade sizes increase by ~8% (from $1,853 to $2,004), yet overall Average Daily PnL decreases from $5,185 (Fear) down to $4,144 (Greed).
   - *Reasoning*: Traders are putting *more* capital on the line during Greed regimes, likely fueled by FOMO, but are actively generating *less* absolute profit. This suggests late-cycle chasing where risk/reward is asymmetrical against the trend.
2. **Paradoxical Shorting Behavior**: 
   - *Data*: The Long/Short ratio drops from nearly neutral (0.98) during Fear, down to heavily short-biased (0.89) during Greed.
   - *Reasoning*: Counterintuitively, as the market trends into Greed, this cohort of traders actively attempts to "fade the top" by aggressively shorting the market. Because Average Daily PnL drops in these same periods, it's evident that top-picking is structurally unprofitable for the average user compared to trading fear-based bottoms.
3. **Segment Specific Vulnerabilities (Scale & Frequency)**: 
   - *Data*: High Size traders absolutely dominate during Fear periods ($9,540 Avg PnL expected) but underperform during Greed ($3,347 Avg PnL). Conversely, Low Size traders double their performance during Greed ($4,589 Avg PnL) versus Fear ($2,575 Avg PnL). 
   - *Reasoning*: High Size (institutional/whales) step in aggressively to provide liquidity and capture highly profitable fear liquidations. Retail / Low Size traders struggle catching falling knives in Fear, but excel at riding established momentum in Greed regimes. Furthermore, 'Frequent' traders experience a catastrophic drop-off in PnL (-$3,013 relative spread) when moving from Fear to Greed, showing over-trading in a greed environment creates death-by-a-thousand-cuts.

### Actionable output (Strategies / Rules of Thumb)
1. **Rule 1 - Algorithmic Frequency Throttling during "Greed"**:
   - *Strategy*: If the Fear/Greed index crosses above 60 (Greed), programmatically implement rate-limiting on 'Frequent' algorithmic setups. Since high-frequency turnover bleeds profitability during these phases, the system should pivot to swing-logic (Infrequent behavior)—targeting holding periods spanning days rather than hours.
2. **Rule 2 - Capital Allocation Reversal based on Cohort Size**:
   - *Strategy*: If managing a 'High Size' portfolio, scale base allocations down by at least 50% during Greed phases, and aggressively scale up limit orders at support levels during "Extreme Fear" days to act as the market-maker for panicked retail. If managing a 'Low Size' account, mandate an automated "no-trade" or drastically reduced position sizing filter when the index flags "Fear" to prevent catching falling knives, deploying capital purely into Greed momentum.

