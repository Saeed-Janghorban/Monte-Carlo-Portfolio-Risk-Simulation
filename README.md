# Quantitative Portfolio Risk Simulator

![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-green)
![Finance](https://img.shields.io/badge/Domain-Quantitative_Finance-purple)
![Status](https://img.shields.io/badge/Status-Active-success)

A Python-based quantitative finance project that combines **Monte Carlo Simulation** and **Cholesky Decomposition** to model correlated asset returns, forecast portfolio performance, and evaluate market risk under uncertainty.

---

## Executive Summary

Financial markets are inherently stochastic, making deterministic forecasting methods insufficient for capturing the full range of possible outcomes. This project adopts a probabilistic approach by generating **10,000 Monte Carlo simulations** over a one-year trading horizon (252 trading days).

The resulting distribution of portfolio values enables investors, analysts, and students of quantitative finance to evaluate potential gains, downside exposure, and tail-risk scenarios in a statistically meaningful framework.

---

## Mathematical Methodology

### 1. Monte Carlo Simulation

Rather than projecting a single expected outcome, the model generates thousands of potential future scenarios using randomly generated market shocks.

This approach provides a probability distribution of future portfolio values and allows risk metrics to be estimated from the simulated outcomes.

### 2. Correlated Asset Modeling with Cholesky Decomposition

Asset returns are rarely independent. To preserve historical relationships between assets, the simulator applies Cholesky Decomposition to the covariance matrix:

[
\Sigma = LL^T
]

where:

* (\Sigma) = covariance matrix
* (L) = lower triangular Cholesky matrix

Correlated returns are then generated as:

[
R_{daily} = \mu + (LZ^T)^T
]

where:

* (\mu) = vector of mean historical returns
* (Z) = matrix of independent standard normal random variables

This process ensures that simulated asset returns maintain the historical correlation structure observed in the dataset.

---

## Simulation Workflow

### Step 1 — Data Ingestion

Historical stock prices are imported from a CSV dataset and indexed by date.

### Step 2 — Return Calculation

Daily logarithmic returns are computed:

```python
returns = np.log(stocks / stocks.shift(1)).dropna()
```

### Step 3 — Statistical Estimation

The simulator calculates:

* Mean daily returns
* Covariance matrix of returns

These serve as the core parameters of the stochastic model.

### Step 4 — Portfolio Construction

Random portfolio weights are generated and normalized such that:

```python
weights /= np.sum(weights)
```

An initial investment value is then assigned.

### Step 5 — Monte Carlo Execution

For each simulation:

* Random shocks are generated
* Correlations are introduced via Cholesky decomposition
* Portfolio daily returns are calculated
* Portfolio values are compounded over the investment horizon

### Step 6 — Risk Analysis

The simulator evaluates:

* Expected portfolio value
* Best-case outcome
* Worst-case outcome
* 95% Value at Risk (VaR)

---

## Core Features

* **10,000 Monte Carlo simulation paths**
* **252-day investment horizon**
* **Correlation-aware return generation**
* **95% Value at Risk (VaR) estimation**
* **Portfolio value distribution analysis**
* **Best and worst scenario identification**
* **Statistical visualization using Matplotlib and Seaborn**

---

## Visual Outputs

The project generates three analytical charts:

### 1. Portfolio Value Distribution

Displays the probability distribution of final portfolio values and highlights the 95% VaR threshold.

### 2. Best Performing Path

Shows the trajectory of the highest-performing simulation.

### 3. Monte Carlo Simulation Matrix

Visualizes all simulated portfolio paths across the investment horizon.

---

## Project Structure

```text
portfolio-risk-simulator/
│
├── Data/
│   └── Stocks_Data.csv
│
├── monte_carlo_simulation.py
├── requirements.txt
├── .gitignore
└── README.md

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn

---

## License

This project is licensed under the MIT License.

---

## Author

Saeed Janghorban

GitHub: https://github.com/Saeed-Janghorban
