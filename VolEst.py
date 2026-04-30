import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import os

# 1. DATA LOADING: Filters out zeros to avoid log(0) errors
def load_man_data(file_name="MAN_data.csv"):
    if not os.path.exists(file_name):
        raise FileNotFoundError(f"Could not find {file_name} in the current directory.")
    
    df = pd.read_csv(file_name)
    
    # Identify the variance column (typically rv5 or rk_parzen)
    col = 'rv5' if 'rv5' in df.columns else ('rk_parzen' if 'rk_parzen' in df.columns else df.columns[1])
    
    # Filter for positive variance only
    valid_data = df[df[col] > 0][col].dropna()
    
    # Volatility is the square root of realized variance
    vol_series = np.sqrt(valid_data)
    return vol_series

# 2. HURST CALIBRATION (Milestone 3)
def estimate_hurst(vol_series, q=2, max_lag=30):
    lags = np.arange(1, max_lag + 1)
    m_q = [] # Explicitly initialized empty list
    
    log_vol = np.log(vol_series)
    
    for lag in lags:
        # Compute q-th order moments of increments
        increments = np.abs(log_vol.diff(lag).dropna())**q
        mean_increment = increments.mean()
        
        if mean_increment > 0:
            m_q.append(mean_increment)
        else:
            # Skip lags that don't produce valid data
            lags = np.delete(lags, np.where(lags == lag))

    # Convert to log-log space for linear regression
    x = np.log(lags).reshape(-1, 1)
    y = np.log(np.array(m_q))
    
    # Ensure all values are finite (no -inf from log(0))
    mask = np.isfinite(y)
    model = LinearRegression().fit(x[mask], y[mask])
    
    # FIX: Extract the scalar from the array to allow formatting
    # model.coef_ is an array, so we take the first element 
    H_estimated = (model.coef_[0] / q)
    
    return H_estimated, lags[mask], np.exp(y[mask])

# 3. ROUGH PATH SIMULATION (Milestone 4)
def simulate_rough_path(H, T=1.0, n_steps=500):
    t = np.linspace(0, T, n_steps)
    C = np.zeros((n_steps, n_steps))
    for i in range(n_steps):
        for j in range(n_steps):
            C[i,j] = 0.5 * (t[i]**(2*H) + t[j]**(2*H) - np.abs(t[i]-t[j])**(2*H))
    
    L = np.linalg.cholesky(C + 1e-10 * np.eye(n_steps))
    Z = np.random.standard_normal(n_steps)
    fbm_path = np.dot(L, Z)
    return t, fbm_path

# --- EXECUTION ---
if __name__ == "__main__":
    try:
        # Load and Calibrate
        vol_data = load_man_data()
        H_est, lags_filtered, m_q_vals = estimate_hurst(vol_data)
        
        # This print statement now works because H_est is a scalar
        print(f"Calibration Successful.")
        print(f"Estimated Hurst Parameter (H): {H_est:.4f}")
        
        # Simulate Rough (H=0.1) vs Smooth (H=0.5)
        t, rough = simulate_rough_path(H=0.1)
        _, smooth = simulate_rough_path(H=0.5)
        
        # Plotting
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.plot(np.log(lags_filtered), np.log(m_q_vals), 'bo-', label='Market Data')
        ax1.set_title(f"Log-Log Scaling (Slope yields H={H_est:.4f})")
        ax1.set_xlabel("log(Lag)")
        ax1.set_ylabel("log(m_q)")
        ax1.grid(True)
        
        ax2.plot(t, rough, label='Rough Path (H=0.1)', color='red', alpha=0.8)
        ax2.plot(t, smooth, label='Brownian Path (H=0.5)', color='blue', alpha=0.4)
        ax2.set_title("Volatility Path Comparison")
        ax2.legend()
        
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Execution Error: {e}")