# Quantitative Model Validation & Market Risk Framework

An institutional-style Python suite implementing **regulatory market risk validation**, **tail-risk backtesting**, and **stochastic interest rate model calibration**. Designed in alignment with **Federal Reserve SR 11-7** and **Basel III** Model Risk Management (MRM) standards to evaluate conceptual soundness, parameter stability, and out-of-sample model performance.

---

## Repository Structure

```text
quant-model-validation/
├── var_backtesting.py           # VaR/ES engines, rolling OOS backtest, Kupiec POF & Basel Traffic Light
├── vasicek_cir_calibration.py   # Vasicek & CIR short-rate simulation, MLE/QMLE calibration & Feller check
├── requirements.txt             # Core scientific dependencies (NumPy, SciPy, Pandas)
├── .gitignore                   # Environment and cache exclusions
└── README.md                    # Technical documentation & validation findings
```

---

## 1. Market Risk VaR, Expected Shortfall & Regulatory Backtesting
**File:** `var_backtesting.py`

### Methodology & Mathematical Formulation
Evaluates 1-day, 99% confidence ($\alpha = 0.99$, tail probability $q = 1 - \alpha = 0.01$) Value-at-Risk (VaR) and Expected Shortfall (ES) across three valuation engines:
* **Historical Simulation:** Non-parametric empirical quantile and conditional tail expectation over a rolling 250-trading-day lookback window.
* **Parametric (Variance-Covariance):** Analytical Gaussian risk metrics:

$$\text{VaR}_\alpha = -(\mu + z_q \sigma), \qquad \text{ES}_\alpha = -\mu + \sigma \frac{\phi(z_q)}{1 - \alpha}$$

* **Monte Carlo Simulation:** 10,000-path stochastic scenario generation under estimated drift ($\mu$) and volatility ($\sigma$).

### Regulatory Validation Suite
* **Leakage-Free Rolling OOS Backtest:** Evaluates 1,000 out-of-sample trading days against fat-tailed (`Student-t`, $\nu = 4$) return dynamics using strict point-in-time 250-day estimation windows.
* **Kupiec Proportion of Failures (POF) Test:** Tests the null hypothesis $H_0: \hat{p} = p$ via the Likelihood Ratio statistic:

$$\text{LR}_{\text{POF}} = -2 \ln \left( \frac{(1 - p)^{T - x} p^x}{(1 - \hat{p})^{T - x} \hat{p}^x} \right) \sim \chi^2_1$$

* **Basel Traffic Light Classification:** Maps scaled 250-day exception counts into **Green** (0–4), **Yellow** (5–9), and **Red** (10+) supervisory capital multiplier zones.

### Key Empirical Validation Findings
| Valuation Model | Observed Exceptions ($T = 1,000$) | Expected Exceptions | Failure Rate ($\hat{p}$) | Kupiec $\text{LR}_{\text{POF}}$ ($p$-value) | Validation Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Historical Simulation** | **11** | 10.0 | 1.10% | 0.0978 ($p = 0.7544$) | Well-calibrated under leptokurtic returns |
| **Parametric (Normal)** | **16** | 10.0 | 1.60% | 3.0766 ($p = 0.0794$) | Underestimates tail risk by 60% due to normality assumption |

---

## 2. Stochastic Interest Rate Modeling & MLE Calibration
**File:** `vasicek_cir_calibration.py`

### Stochastic Differential Equations (SDEs)
Simulates and calibrates single-factor mean-reverting short-rate processes over a 5-year daily horizon ($\Delta t = 1/252$, $N = 1,260$ steps):
* **Vasicek Model (Ornstein-Uhlenbeck):**

$$dr_t = \kappa(\theta - r_t)\,dt + \sigma\,dW_t$$

* **Cox-Ingersoll-Ross (CIR) Model:**

$$dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t$$

*(Discretized using a full-truncation Euler-Maruyama scheme $r_t^+ = \max(r_t, 0)$ to preserve numerical stability).*

### Calibration & Conceptual Soundness Checks
* **Vasicek Exact MLE:** Maximizes the exact Gaussian transition log-likelihood $r_{t+1} \mid r_t \sim \mathcal{N}\!\left(r_t e^{-\kappa\Delta t} + \theta(1 - e^{-\kappa\Delta t}),\, \frac{\sigma^2}{2\kappa}(1 - e^{-2\kappa\Delta t})\right)$ via bounded `L-BFGS-B` optimization.
* **CIR Quasi-MLE (QMLE) & Feller Condition:** Estimates $(\hat{\kappa}, \hat{\theta}, \hat{\sigma})$ via Euler transition density optimization and verifies the **Feller Condition** ($2\kappa\theta > \sigma^2$) required to guarantee strictly positive rates in continuous time.

### Calibration Benchmark Results
*True Data-Generating Parameters: $\kappa = 1.20$, $\theta = 0.0600$, $\sigma_{\text{Vasicek}} = 0.0200$, $\sigma_{\text{CIR}} = 0.0800$.*

| Model | $\hat{\kappa}$ (Mean Reversion) | $\hat{\theta}$ (Long-Term Mean) | $\hat{\sigma}$ (Volatility) | Feller Condition ($2\hat{\kappa}\hat{\theta} > \hat{\sigma}^2$) | Validation Diagnostic |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Vasicek (Exact MLE)** | 3.5609 | 0.0515 | **0.0199** | N/A (Gaussian) | Diffusion ($\hat{\sigma}$) recovered within 0.5%; finite-sample upward drift bias in $\hat{\kappa}$ |
| **CIR (Euler QMLE)** | 3.5331 | 0.0514 | **0.0789** | **Satisfied (`True`)** | Non-negativity boundary condition holds; volatility recovered within 1.4% |

---

## Regulatory & Governance Alignment
This repository demonstrates core independent validation controls emphasized under **SR 11-7**:
1. **Evaluation of Conceptual Soundness:** Challenging distributional assumptions (Normal vs. fat-tailed returns) and boundary constraints (negative rate allowance in Vasicek vs. Feller condition in CIR).
2. **Ongoing Monitoring & Outcomes Analysis:** Automated rolling out-of-sample backtesting, hypothesis testing ($\text{LR}_{\text{POF}}$), and Basel exception zone tracking.
3. **Model Limitations & Diagnostic Reporting:** Documenting known econometric edge cases, such as finite-sample upward bias when estimating mean-reversion speed ($\kappa$) over short historical windows.

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/AnuragPatkar/quant-model-validation.git
cd quant-model-validation

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
.\venv\Scripts\Activate.ps1     # Windows PowerShell

# 3. Install dependencies and run validation suites
pip install -r requirements.txt
python var_backtesting.py
python vasicek_cir_calibration.py
```

