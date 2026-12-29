import numpy as np
from scipy.stats import norm, chi2

def compute_var_es(returns : np.ndarray,alpha:float=0.99,n_sims:int = 10000) -> dict:
    """Compute historical, Parametric and Monte Carlo Var & Expected shortfall."""

    q = 1 - alpha
    mu , sigma = np.mean(returns),np.std(returns,ddof=1)

    # Historical simulation
    hist_var = -np.percentile(returns , q * 100)
    hist_es = -np.mean(returns[returns <= -hist_var])

    # parametric (variance and covariance)
    z = norm.ppf(q)
    param_var = -(mu + z * sigma)
    param_es = -mu + sigma * (norm.pdf(z)/q)

    # monte carlo simulation
    rng = np.random.default_rng(42)
    sim_returns = rng.normal(mu,sigma,size= n_sims)
    mc_var = -np.percentile(sim_returns,q*100)
    mc_es = -np.mean(sim_returns[sim_returns <= -mc_var])

    return {
        "Historical":(hist_var,hist_es),
        "Parametric":(param_var,param_es),
        "Monte_carlo":(mc_var,mc_es)
    }


def kupiec_pof_test(exceptions:int,total_obs:int,alpha:float=0.99) -> dict:
    """ Kupice proportion of failures (POF) Likelihood Ratio test & Bassel traffic light."""
    p = 1 - alpha
    p_hat =  exceptions / total_obs

    if p_hat == 0 or p_hat == 1:
        lr_pof = np.nan
        p_value = np.nan
    else:
        num = ((1-p) ** (total_obs -exceptions)) * (p ** exceptions)
        den = ((1-p_hat) ** (total_obs - exceptions)) * (p_hat ** exceptions)
        lr_pof = -2.0 * np.log(num/den)
        p_value = 1.0 - chi2.cdf(lr_pof,df=1)

    # Bassel trafic light zone (Scaled to standard 250 trading days)
    scaled_exc = exceptions * (250.0 / total_obs)
    if scaled_exc <=4 :
        zone = "GREEN (Model Accepted)"
    elif scaled_exc <= 9:
        zone = "Yellow (Supervisory Scrunity)"
    else:
        zone = "Red (Model Rejected)"

    return {
        "Exceptions:":exceptions,
        "Expected Exceptions:":round(total_obs * p,2),
        "Failure Rate %": round(p_hat * 100,3),
        "Kupiec LR":round(lr_pof,4),
        "p_value":round(p_value,4),
        "Reject H0 at 5%": bool(p_value < 0.05) if not np.isnan(p_value) else False,
        "Basel Zone:":zone

}

if __name__ == "__main__":
    # Simulate 1,250 days (~5 years) of fat-tailed returns (Student-t) to test model risk
    rng = np.random.default_rng(101)
    returns = rng.standard_t(df=4, size=1250) * 0.012

    # Rolling 250-day window backtest (1,000 OOS test days)
    window = 250
    alpha = 0.99
    param_exceptions = 0
    hist_exceptions = 0

    for t in range(window, len(returns)):
        train = returns[t - window : t]
        realized_loss = -returns[t]
        metrics = compute_var_es(train, alpha=alpha)
        if realized_loss > metrics["Parametric"][0]:
            param_exceptions += 1
        if realized_loss > metrics["Historical"][0]:
            hist_exceptions += 1

    print("--- Point-in-Time Risk Metrics (Last 250 Days) ---")
    for method, (v, es) in compute_var_es(returns[-250:], alpha).items():
        print(f"{method:12s} | 99% VaR: {v:.4f} | 99% ES: {es:.4f}")

    print("\n--- Regulatory Backtest (1,000 OOS Days) ---")
    print("Parametric VaR :", kupiec_pof_test(param_exceptions, len(returns) - window, alpha))
    print("Historical VaR :", kupiec_pof_test(hist_exceptions, len(returns) - window, alpha))