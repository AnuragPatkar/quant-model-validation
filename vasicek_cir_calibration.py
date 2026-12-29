import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

def simulate_vasicek(r0: float, kappa: float, theta: float, sigma: float, dt: float, n_steps: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rates = np.zeros(n_steps + 1)
    rates[0] = r0
    z = rng.standard_normal(n_steps)
    for t in range(n_steps):
        rates[t + 1] = rates[t] + kappa * (theta - rates[t]) * dt + sigma * np.sqrt(dt) * z[t]
    return rates

def simulate_cir(r0: float, kappa: float, theta: float, sigma: float, dt: float, n_steps: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rates = np.zeros(n_steps + 1)
    rates[0] = r0
    z = rng.standard_normal(n_steps)
    for t in range(n_steps):
        r_pos = max(rates[t], 0.0)  # Full truncation scheme to prevent sqrt of negative
        rates[t + 1] = r_pos + kappa * (theta - r_pos) * dt + sigma * np.sqrt(r_pos * dt) * z[t]
    return rates

def calibrate_vasicek_mle(rates: np.ndarray, dt: float) -> dict:
    """Exact transition density MLE for Vasicek: r_{t+1} | r_t ~ Normal(mean, var)."""
    r_t, r_next = rates[:-1], rates[1:]

    def neg_log_likelihood(params):
        kappa, theta, sigma = params
        if kappa <= 1e-6 or sigma <= 1e-6:
            return 1e10
        exp_k = np.exp(-kappa * dt)
        mean = r_t * exp_k + theta * (1.0 - exp_k)
        var = (sigma ** 2 / (2.0 * kappa)) * (1.0 - np.exp(-2.0 * kappa * dt))
        return -np.sum(norm.logpdf(r_next, loc=mean, scale=np.sqrt(var)))

    res = minimize(neg_log_likelihood, x0=[0.5, np.mean(rates), 0.02], method="L-BFGS-B", bounds=[(1e-5, 20), (-0.1, 0.5), (1e-5, 1.0)])
    k_hat, th_hat, sig_hat = res.x
    return {"kappa": round(k_hat, 4), "theta": round(th_hat, 4), "sigma": round(sig_hat, 4), "neg_LL": round(res.fun, 2)}

def calibrate_cir_qmle(rates: np.ndarray, dt: float) -> dict:
    """Quasi-MLE for CIR short-rate model + Feller condition validation."""
    r_t, r_next = rates[:-1], rates[1:]

    def neg_log_likelihood(params):
        kappa, theta, sigma = params
        if kappa <= 1e-6 or theta <= 1e-6 or sigma <= 1e-6:
            return 1e10
        mean = r_t + kappa * (theta - r_t) * dt
        std = sigma * np.sqrt(np.maximum(r_t, 1e-8) * dt)
        return -np.sum(norm.logpdf(r_next, loc=mean, scale=std))

    res = minimize(neg_log_likelihood, x0=[0.5, np.mean(rates), 0.05], method="L-BFGS-B", bounds=[(1e-5, 20), (1e-5, 0.5), (1e-5, 1.0)])
    k_hat, th_hat, sig_hat = res.x
    feller_satisfied = bool(2 * k_hat * th_hat > sig_hat ** 2)
    return {
        "kappa": round(k_hat, 4),
        "theta": round(th_hat, 4),
        "sigma": round(sig_hat, 4),
        "Feller_Condition_Met": feller_satisfied,
        "neg_LL": round(res.fun, 2),
    }

if __name__ == "__main__":
    dt = 1 / 252  # Daily steps
    n_steps = 252 * 5  # 5 years

    # True parameters: kappa=1.2, theta=0.06 (6%), sigma=0.02
    vasicek_rates = simulate_vasicek(r0=0.04, kappa=1.2, theta=0.06, sigma=0.02, dt=dt, n_steps=n_steps)
    cir_rates = simulate_cir(r0=0.04, kappa=1.2, theta=0.06, sigma=0.08, dt=dt, n_steps=n_steps)

    print("Vasicek MLE Calibration :", calibrate_vasicek_mle(vasicek_rates, dt))
    print("CIR QMLE Calibration    :", calibrate_cir_qmle(cir_rates, dt))
