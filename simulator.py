import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Simple relative path for GitHub (or replace with your absolute path like "f:\\Drive F\\...")
Data_address = "Data/Stocks_Data.csv"

# ==============================================================================
# DATA INGESTION & QUANTITATIVE METRICS
# ==============================================================================
print("\n[SYSTEM] Initializing Data Ingestion...")
try:
    stocks = pd.read_csv(Data_address, index_col="Date", parse_dates=True)
except FileNotFoundError:
    print(f"[ERROR] Could not find the dataset at {Data_address}")
    print("Please ensure 'All.csv' is placed inside the 'data' folder.")
    exit()

returns = np.log(stocks/stocks.shift(1)).dropna()
mean_returns = returns.mean()
cov_matrix = returns.cov()

weights = np.random.random(len(mean_returns))
weights /= np.sum(weights)
portfolio_return = np.sum(mean_returns * weights)

# ==============================================================================
# MONTE CARLO SIMULATION ENGINE (CHOLESKY DECOMPOSITION)
# ==============================================================================
simulations = 10000
days = 252
initial_portfolio_value = 10000

print(f"[SYSTEM] Running {simulations:,} Monte Carlo simulations over {days} days...")
portfolio_simulations = np.zeros((days, simulations))
L = np.linalg.cholesky(cov_matrix)

for i in range(simulations):
    Z = np.random.normal(size=(days, len(weights)))
    daily_returns = mean_returns.values + np.dot(L, Z.T).T
    portfolio_daily_returns = np.dot(daily_returns, weights)
    portfolio_simulations[:, i] = initial_portfolio_value * np.cumprod(np.exp(portfolio_daily_returns))

final_results = portfolio_simulations[-1, :]
var_95 = np.percentile(final_results, 5)

# ==============================================================================
# RISK ANALYSIS, CONSOLE REPORTING & VISUALIZATION
# ==============================================================================

# --- PLOT 1: Value at Risk (VaR) Distribution ---
print("\n" + "="*50)
print("PLOT 1 SUMMARY: RISK DISTRIBUTION (VaR)")
print("="*50)
print(f" Initial Investment    : ${initial_portfolio_value:,.2f}")
print(f" Expected Mean Value   : ${np.mean(final_results):,.2f}")
print(f" 95% Value at Risk     : ${var_95:,.2f}")
print(f" Absolute Worst Case   : ${np.min(final_results):,.2f}")
print(f" Absolute Best Case    : ${np.max(final_results):,.2f}")
print("-" * 50)
print(" -> Displaying Histogram... (Close window to continue)")

plt.figure(figsize=(10, 6))
sns.histplot(final_results, bins=50, kde=True, color="skyblue")
plt.axvline(var_95, color="red", linestyle="--", label=f"VaR (95%): ${var_95:,.0f}")
plt.axvline(initial_portfolio_value, color="black", label="Original Investment")
plt.title("Portfolio Value Distribution After One Year (252 Days)")
plt.xlabel("Final Value of Portfolio ($)")
plt.ylabel("Number of Scenarios")
plt.legend()
plt.show()

# --- PLOT 2: Best Performing Simulation Trajectory ---
best_index = final_results.argmax()
best_value = final_results[best_index]
best_return_pct = ((best_value - initial_portfolio_value) / initial_portfolio_value) * 100

print("\n" + "="*50)
print("PLOT 2 SUMMARY: OPTIMAL TRAJECTORY")
print("="*50)
print(f" Scenario Number      : #{best_index}")
print(f" Highest Final Value   : ${best_value:,.2f}")
print(f" Highest Return        : {best_return_pct:,.2f}%")
print("-" * 50)
print(" -> Displaying Best Case Trajectory... (Close window to continue)")

plt.figure(figsize=(10, 6))
plt.plot(portfolio_simulations[:, best_index])
plt.axhline(y=initial_portfolio_value, color="black", linestyle="--", label="Initial Investment")
plt.title("Trajectory of the Best Performing Simulation")
plt.xlabel("Trading Days")
plt.ylabel("Portfolio Value ($)")
plt.grid(True, alpha=0.4)
plt.legend()
plt.show()

# --- PLOT 3: All Simulation Trajectories ---
print("\n" + "="*50)
print("PLOT 3 SUMMARY: SIMULATION MATRIX")
print("="*50)
print(f" Total Paths Simulated : {simulations}")
print(f" Time Horizon          : {days} Trading Days")
print("-" * 50)
print(" -> Displaying All Monte Carlo Paths... (Close window to exit)")

plt.figure(figsize=(10, 6))
plt.plot(portfolio_simulations)
plt.title("All 10,000 Monte Carlo Simulation Paths")
plt.xlabel("Trading Days")
plt.ylabel("Portfolio Value ($)")
plt.show()

print("\n[SYSTEM] Simulation execution completed successfully.\n")