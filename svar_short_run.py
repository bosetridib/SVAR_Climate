import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# from Data import fred_macro_variables, macro_df, climate_df

meta_data = pd.read_csv('macro_climate_data.csv', index_col=0, parse_dates=True).asfreq('MS')

def valid_slice(df):
    return df.loc[df.dropna().index.min():][df.loc[df.dropna().index.min():].isna().any(axis=1).cumsum() == 0]

# Obtain the required columns
ys = meta_data[[
    'ACI', 'T90', 'Rx5Day', 'WP90', 'zndx', 'us_tavg_anomaly_short', 'us_tmax_anomaly_short',
    'PCEPILFE', 'PCEPI', 'W875RX1', 'DPCERA3M086SBEA', 'ebp', 'BAA10YM', 'macro_h1', 'financial_h1', 'MICH'
]]
# Slice between the first and last valid index
ys_core = ys[['T90', 'Rx5Day', 'zndx', 'W875RX1', 'PCEPILFE', 'ebp', 'macro_h1']]
ys_expectations = ys[['T90', 'Rx5Day', 'zndx', 'W875RX1', 'PCEPILFE', 'ebp', 'macro_h1', 'MICH']]

ys_core = valid_slice(ys_core)
ys_expectations = valid_slice(ys_expectations)

# Necessary transformations
ys_core_delta = ys_core.copy()
ys_core_delta[['W875RX1']] = np.log(ys_core_delta[['W875RX1']]).diff() * 100
ys_core_delta[['PCEPILFE']] = np.log(ys_core_delta[['PCEPILFE']]).diff().diff() * 100
ys_core_delta = ys_core_delta.dropna()

ys_expectations_delta = ys_expectations.copy()
ys_expectations_delta[['W875RX1']] = np.log(ys_expectations_delta[['W875RX1']]).diff() * 100
ys_expectations_delta[['PCEPILFE']] = np.log(ys_expectations_delta[['PCEPILFE']]).diff().diff() * 100
ys_expectations_delta[['MICH']] = ys_expectations_delta[['MICH']].diff()
ys_expectations_delta = ys_expectations_delta.dropna()

# Stationarity
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox

def stationary_diagnostics(df):
    records = []
    for col in df.columns:
        x = df[col].values.astype(np.float64)
        # Augmented Dickey-Fuller (ADF) Stationarity Test
        adf_x = adfuller(x, regression='c', autolag="AIC", result_object=True)
        adf_stat = adf_x.statistic; adf_pval = adf_x.pvalue
        # KPSS test
        kpss_x = kpss(x, regression='c', nlags='auto', result_object=True)
        kpss_stat = kpss_x.statistic; kpss_pval = kpss_x.pvalue
        # Ljung-Box test of autocorrelation in residuals
        lb_x = acorr_ljungbox(x, lags=[6, 12])
        records.append({
            "Variable": col,
            "ADF_Stat": round(adf_stat, 3),
            "ADF_p": round(adf_pval, 4),
            "KPSS_Stat": round(kpss_stat, 3),
            "KPSS_p": round(kpss_pval, 4),
            "lb_6lag_stat" : lb_x.iloc[0,0], "lb_6lag_pval" : lb_x.iloc[0,1],
            "lb_12lag_stat" : lb_x.iloc[1,0], "lb_12lag_pval" : lb_x.iloc[1,1]
        })
    return pd.DataFrame(records).set_index("Variable")

stationary_diagnostics(ys_expectations_delta)

# Obtain the filtered climate data
from statsmodels.tsa.tsatools import lagmat
clim_col = ['T90', 'Rx5Day', 'zndx']
X_climate = lagmat(ys_core[clim_col], maxlag=12, use_pandas=True, trim='both')
X_climate['t'] = np.linspace(0, 1, len(X_climate))
Y_climate = ys_core[clim_col].loc[X_climate.index]

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

tscv = TimeSeriesSplit(n_splits=5)
# Stage 1: Smooth trend on 't' + linear lags 1–12
lin_pipe = Pipeline([
    ('prep', ColumnTransformer([
        ('trend', SplineTransformer(n_knots=4, degree=3, extrapolation='linear'), ['t']),
        ('lags', StandardScaler(), list(X_climate.columns[:-1]))
    ])),
    ('ridge', Ridge())
])

# Stage 2: Your RBF KernelRidge on recent lags 1–3 for remaining nonlinear dynamics
clim_mod = KernelRidge(kernel='rbf')
nl_pipe = Pipeline([('sc', StandardScaler()), ('krr', clim_mod)])

short_lags = [c for c in list(X_climate.columns[:-1]) if int(c.split('.L.')[1]) <= 3]

Residual_climate = pd.DataFrame(index=Y_climate.index, columns=clim_col, dtype=float)
diag_rows = []

for col in clim_col:
    y = Y_climate[col]

    # Fit Stage 1
    gs_lin = GridSearchCV(
        lin_pipe,
        {'ridge__alpha': [0.01, 0.1, 1.0, 5.0, 10.0]},
        cv=tscv,
        scoring='neg_mean_squared_error'
    )
    gs_lin.fit(X_climate, y)
    r_lin = y - gs_lin.best_estimator_.predict(X_climate)

    # Fit Stage 2 on Stage-1 residuals
    gs_nl = GridSearchCV(
        nl_pipe,
        {
            'krr__alpha': np.logspace(-1, 3, 9),
            'krr__gamma': [0.01, 0.03, 0.1, 0.3]
        },
        cv=tscv,
        scoring='neg_mean_squared_error'
    )
    gs_nl.fit(X_climate[short_lags], r_lin)

    # Keep Stage-2 nonlinear term only if it beats predicting 0 in CV
    lin_cv_mse = np.mean([np.mean(r_lin.iloc[val] ** 2) for _, val in tscv.split(X_climate)])
    use_nl = (-gs_nl.best_score_) < lin_cv_mse
    r_final = r_lin - gs_nl.best_estimator_.predict(X_climate[short_lags]) if use_nl else r_lin
    Residual_climate[col] = r_final

    # Diagnostics
    lb = acorr_ljungbox(r_final, lags=[6, 12], return_df=True)
    diag_rows.append({
        'Variable': col,
        'Used_KRR': use_nl,
        'ADF_p': round(adfuller(r_final, regression='c', autolag='AIC')[1], 4),
        'KPSS_p': round(kpss(r_final, regression='c', nlags='auto')[1], 4),
        'LB6_p': round(lb.loc[6, 'lb_pvalue'], 4),
        'LB12_p': round(lb.loc[12, 'lb_pvalue'], 4),
    })

diag_df = pd.DataFrame(diag_rows).set_index('Variable')
print(diag_df)

import statsmodels.api as sm
# 1. Combine filtered climate residuals with aligned macro columns
macro_cols_core = ['W875RX1', 'PCEPILFE', 'ebp', 'macro_h1']
df_panel_core = pd.concat(
    [Residual_climate, ys_core_delta.loc[Residual_climate.index, macro_cols_core]],
    axis=1
)
macro_cols_expectations = ['W875RX1', 'PCEPILFE', 'ebp', 'macro_h1', 'MICH']
df_panel_expectations = pd.concat(
    [Residual_climate, ys_expectations_delta.loc[:, macro_cols_expectations]],
    axis=1
).dropna()

#### you must choose and choose wisely
df_panel = df_panel_core.copy()
macro_cols = macro_cols_core.copy()

# df_panel = df_panel_expectations.copy()
# macro_cols = macro_cols_expectations.copy()
#########

# Build 11 calendar-month dummies + intercept (assumes DatetimeIndex or PeriodIndex)
months = pd.to_datetime(df_panel.index).month if not hasattr(df_panel.index, 'month') else df_panel.index.month
month_dummies = pd.get_dummies(months, prefix='m', drop_first=True, dtype=float)
month_dummies.index = df_panel.index
X_seas = sm.add_constant(month_dummies)

# Restriction matrix testing all 11 month dummies jointly = 0 (skipping intercept at col 0)
R = np.eye(X_seas.shape[1])[1:]

# 3. Run HAC F-test per variable
rows = []
for col in df_panel.columns:
    res = sm.OLS(df_panel[col], X_seas).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    ft = res.f_test(R)
    fval = np.asarray(ft.fvalue).item()
    pval = np.asarray(ft.pvalue).item()
    rows.append({
        'Variable': col,
        'F_stat': round(fval, 4),
        'p_val': round(pval, 4),
        'Seasonal': pval < 0.05
    })

seas_df = pd.DataFrame(rows).set_index('Variable')
print(seas_df)

# 4. Run ONLY if any variable has Seasonal == True (p_val < 0.05)
for col in seas_df.index[seas_df['Seasonal']]:
    df_panel[col] = df_panel[col] - df_panel.groupby(months)[col].transform('mean')


# Jiao–Pretis–Schwarz (2024) outlier-distortion test
from scipy.stats import norm, chi2

def huber_skip_iis(y, X, alpha=0.01, max_iter=15):
    """Iterated 1-step Huber-skip M-estimator (IIS equivalent)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    c = norm.ppf(1.0 - alpha / 2.0)
    psi_c = 1.0 - alpha
    tau2 = psi_c - 2.0 * c * norm.pdf(c)
    sigma_corr = np.sqrt(tau2 / psi_c)  # truncated-normal scale correction

    # Robust initialization (Huber RLM + MAD) prevents outlier masking
    rlm = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    resid = y - X @ rlm.params
    sigma = max(1.4826 * np.median(np.abs(resid - np.median(resid))), 1e-8)

    keep_prev = np.ones(n, dtype=bool)
    beta = rlm.params.copy()
    for _ in range(max_iter):
        keep = np.abs(resid) <= c * sigma
        if keep.sum() <= k + 2:
            keep = keep_prev
            break
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        resid = y - X @ beta
        sigma = max(np.sqrt(np.mean(resid[keep] ** 2)) / sigma_corr, 1e-8)
        if np.array_equal(keep, keep_prev):
            break
        keep_prev = keep
    return beta, ~keep, resid, sigma

def outlier_distortion_test(y, X, test_idx, alpha=0.01, n_boot=300, seed=42):
    """Asymptotic + parametric-null bootstrap distortion test on selected slopes."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    n = len(y)
    rng = np.random.default_rng(seed)

    beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    beta_iis, is_outlier, _, sigma_iis = huber_skip_iis(y, X, alpha=alpha)
    delta_obs = np.atleast_1d((beta_ols - beta_iis)[test_idx])

    # 1. Asymptotic Hausman-type test under H0
    c = norm.ppf(1.0 - alpha / 2.0)
    tau2 = (1.0 - alpha) - 2.0 * c * norm.pdf(c)
    XtX_inv = np.linalg.pinv(X.T @ X)
    sub_cov = (sigma_iis ** 2) * (1.0 / tau2 - 1.0) * XtX_inv[np.ix_(test_idx, test_idx)]
    W_asymp = float(delta_obs @ np.linalg.pinv(sub_cov) @ delta_obs)
    p_asymp = float(1.0 - chi2.cdf(W_asymp, df=len(test_idx)))

    # 2. Parametric bootstrap under H0 (no outliers; preserves natural tails)
    y_hat_clean = X @ beta_iis
    deltas_b = np.empty((n_boot, len(test_idx)))
    for b in range(n_boot):
        y_star = y_hat_clean + rng.normal(0.0, sigma_iis, size=n)
        b_ols_s, *_ = np.linalg.lstsq(X, y_star, rcond=None)
        b_iis_s, _, _, _ = huber_skip_iis(y_star, X, alpha=alpha, max_iter=8)
        deltas_b[b] = (b_ols_s - b_iis_s)[test_idx]

    cov_inv = np.linalg.pinv(np.cov(deltas_b, rowvar=False))
    W_boot_obs = float(delta_obs @ cov_inv @ delta_obs)
    centered = deltas_b - deltas_b.mean(axis=0, keepdims=True)
    W_boot = np.einsum('bi,ij,bj->b', centered, cov_inv, centered)
    p_boot = float((np.sum(W_boot >= W_boot_obs) + 1) / (n_boot + 1))

    return {
        'W_asymp': round(W_asymp, 2),
        'p_asymp': round(p_asymp, 4),
        'W_boot': round(W_boot_obs, 2),
        'p_boot': round(p_boot, 4),
        'n_outliers': int(is_outlier.sum()),
        'pct_outliers': round(100.0 * is_outlier.mean(), 2),
        'max_abs_diff': round(float(np.max(np.abs(delta_obs))), 4),
        'outlier_mask': is_outlier,
    }


clim_lags = lagmat(df_panel[clim_col], maxlag=3, trim='both', original='in', use_pandas=True)
summary_rows = []
outlier_mask = pd.DataFrame(index=clim_lags.index, columns=macro_cols, dtype=bool)

for col in macro_cols:
    y_lags = lagmat(df_panel[[col]], maxlag=3, trim='both', original='ex', use_pandas=True)
    X_df = sm.add_constant(pd.concat([clim_lags, y_lags], axis=1, join='inner'))
    y_ser = df_panel.loc[X_df.index, col]
    clim_idx = [i for i, c in enumerate(X_df.columns) if c in clim_lags.columns]

    res = outlier_distortion_test(y_ser, X_df, test_idx=clim_idx, alpha=0.01, n_boot=300)
    outlier_mask.loc[X_df.index, col] = res.pop('outlier_mask')
    summary_rows.append({'Macro_Var': col, **res})

audit_df = pd.DataFrame(summary_rows).set_index('Macro_Var')
print(audit_df)

# Inspect & save flagged dates (audit mask only—do NOT drop rows)
flagged_dates = outlier_mask[outlier_mask.any(axis=1)]
print(f"\nTotal flagged months: {len(flagged_dates)}")
print(flagged_dates.tail(15))

standardize_params = pd.concat([df_panel.mean(), df_panel.std()], axis=1, sort=False)
standardize_params.columns = ['mean', 'std']

temp_1 = (df_panel.copy(), standardize_params.copy())
temp_2 = (seas_df.copy(), audit_df.copy(), macro_cols.copy(), outlier_mask.copy())

# import pickle
# # Save the results to a file
# with open('data.pkl', 'wb') as f:
#     pickle.dump({
#         'core' : temp_1, # (df_panel, standardize_params),
#         'audit_core' : temp_2, # (seas_df, audit_df, macro_cols_core),
#         'expectations' : (df_panel, standardize_params),
#         'audit_expectations' : (seas_df, audit_df, macro_cols, outlier_mask),
#         'residual_climate' : Residual_climate
#     }, f)

import pickle
with open('data.pkl', 'rb') as f:  # change filename if saved as 'data.pkl'
    data = pickle.load(f)

df_panel_core, standardize_params_core = data['core']
seas_df_core, audit_df_core, macro_cols_core, outlier_mask_core = data['audit_core']

df_panel_expectations, standardize_params_expectations = data['expectations']
seas_df_expectations, audit_df_expectations, macro_cols_expectations, outlier_mask_expectations = data['audit_expectations']

Residual_climate = data['residual_climate']

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.tsatools import lagmat
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import statsmodels.api as sm

import math, zlib

def lz(s, dtype):
    x = np.asarray(s, float)
    if np.issubdtype(np.dtype(dtype), np.integer):
        lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
        r = x.max() - x.min()
        b = (np.zeros_like(x, dtype) if r == 0 else np.round(lo + (hi - lo) * (x - x.min()) / r).astype(dtype)).tobytes()
    else:
        b = x.astype(dtype).tobytes()
    return len(zlib.compress(b)) / len(b)

def spec_ent(s):
    P = np.abs(np.fft.rfft(np.asarray(s, float) - np.mean(s)))[1:] ** 2
    p = P[P > 0] / P.sum()
    return float(-np.sum(p * np.log(p)) / np.log(len(P)))

def dim_h(s):
    x = np.asarray(s, float)
    v1 = np.mean(np.diff(x) ** 2)
    v2 = np.mean((x[2:] - x[:-2]) ** 2)
    h = np.clip(0.5 * np.log2((v2 + 1e-12) / (v1 + 1e-12)), 0.01, 0.99)
    return float(2.0 - h)

def perm_ent(s, m=3):
    pats = np.argsort(np.lib.stride_tricks.sliding_window_view(np.asarray(s, float), m), axis=1)
    _, c = np.unique(pats, axis=0, return_counts=True)
    p = c / c.sum()
    return float(-np.sum(p * np.log(p)) / math.log(math.factorial(m)))

def screen_complexity(df):
    out = pd.DataFrame({
        'LZ_int8': df.apply(lz, dtype=np.int8),
        'LZ_f32':  df.apply(lz, dtype=np.float32),
        'LZ_f64':  df.apply(lz, dtype=np.float64),
        'SpecEnt': df.apply(spec_ent),
        'PermEnt': df.apply(perm_ent),
        'Dim_H': df.apply(dim_h)
    }).round(4)
    c = out['LZ_f32'].to_numpy()
    J_LZ = pd.DataFrame(np.minimum.outer(c, c), index=df.columns, columns=df.columns).round(4)
    return out, J_LZ

res, J_LZ = screen_complexity(df_panel_core)
print(res, "\n\nMin J_LZ (f32):", J_LZ.to_numpy().min())

res, J_LZ = screen_complexity(df_panel_expectations)
print(res, "\n\nMin J_LZ (f32):", J_LZ.to_numpy().min())


##################################################################

df_core_std, df_exp_std = (
    (df_panel_core - standardize_params_core['mean']) / standardize_params_core['std'] ,
    (df_panel_expectations - standardize_params_expectations['mean']) / standardize_params_expectations['std']
)
df_std = df_core_std.copy()
outlier_mask = outlier_mask_core.copy()

from tigramite import data_processing as pp
from tigramite.lpcmci import LPCMCI
from tigramite.independence_tests.robust_parcorr import RobustParCorr
from cdans import CDANs

def build_climate_assumptions(n_vars, n_clim=3, tau_max=3):
    la = {j: {} for j in range(n_vars)}
    for j in range(n_vars):
        for i in range(n_vars):
            if i != j:
                if i < n_clim and j >= n_clim:
                    la[j][(i, 0)] = 'o?>'
                elif i >= n_clim and j < n_clim:
                    la[j][(i, 0)] = '<?o'
                else:
                    la[j][(i, 0)] = 'o?o'
            for tau in range(1, tau_max + 1):
                if not (i >= n_clim and j < n_clim):
                    la[j][(i, -tau)] = 'o?>'
    return la

def run_lpcmci_audit(df_std, n_clim=3, tau_max=3, alphas=(0.01, 0.05, 0.10)):
    cols = list(df_std.columns)
    data = pp.DataFrame(df_std.to_numpy(float), var_names=cols)
    la = build_climate_assumptions(len(cols), n_clim, tau_max)
    lpcmci = LPCMCI(dataframe=data, cond_ind_test=RobustParCorr(), verbosity=0)
    out = {}
    for a in alphas:
        g = lpcmci.run_lpcmci(link_assumptions=la, tau_min=0, tau_max=tau_max, pc_alpha=a)['graph']
        edges = [(cols[i], cols[j], tau, g[i, j, tau])
                 for i in range(len(cols)) for j in range(len(cols))
                 for tau in range(tau_max + 1)
                 if g[i, j, tau] != '' and (tau > 0 or i < j)]
        out[a] = {'graph': g, 'edges': edges}
        print(f"\n[LPCMCI alpha={a}] {len(edges)} edges:")
        for s, d, t, sym in edges:
            print(f"  {s}(t-{t}) {sym} {d}(t)")
    return out

def run_cdans_audit(df_std, tau_max=3, alpha=0.05, ci_test="kci"):
    cols = list(df_std.columns)
    res = CDANs(tau_max=tau_max, alpha=alpha, ci_test=ci_test).fit(df_std.to_numpy(float))
    g = res.graph
    changing = [cols[i] if isinstance(i, (int, np.integer)) else i for i in g.changing_modules]
    lagged = [(cols[s], cols[d], lag) for s, d, lag in sorted(g.lagged_edges)]
    contemp = pd.DataFrame(g.contemp_adj, index=cols, columns=cols)
    print(f"\n[CDANs {ci_test}] Changing modules:", changing)
    print("Lagged edges:", lagged)
    print("Contemporaneous adj:\n", contemp)
    return res

import os
import torch
import torch.nn.functional as F
import pandas as pd
from LIN.models.LIN_GaussianNet import LIN_GaussianNet
from LIN.models.model_utils import get_h

class MaskedLIN(LIN_GaussianNet):
    def __init__(self, *args, n_clim=3, **kwargs):
        self.n_clim = n_clim
        super().__init__(*args, **kwargs)
        with torch.no_grad():
            self.G.data.uniform_(-0.2, 0.05)  # sparse start prevents h~400 stall
            self.G.data[:, n_clim:, :n_clim] = -self.G_cut_bd
            self.G.data[0].fill_diagonal_(-self.G_cut_bd)
            self.last_h = get_h(self).item() / self.h_normalizer

    @torch.no_grad()
    def update_parameters(self):
        super().update_parameters()
        self.G.data[:, self.n_clim:, :self.n_clim] = -self.G_cut_bd

# 1. Fit on df_std (first 3 cols MUST be T90, Rx5Day, zndx)
torch.manual_seed(42)
X_t = torch.tensor(df_std.to_numpy(float), dtype=torch.float32)
d, P, K = X_t.shape[1], 4, 3  # P=4 -> lag 0 + lags 1..3; test K in {2, 3, 4}
save_path = f'lin_core_K{K}.pth'
if os.path.exists(save_path):
    os.remove(save_path)

model = MaskedLIN(
    d=d, P=P, E=K,
    intv_args={'hidden_dim': 8, 'n_hidden_lyr': 1},  # keep small for T~600
    best_model_path=save_path,
    device='cpu',
    lgr_init=1e-2,
)
best = model.fit(
    X_t,
    epoch=100,
    lr=1e-2,
    lr_net=1e-2,
    batch_size=128,
    train_sample=0.8,
    struct_pnt_coeff=(0.05, 0.05, 0.0),
    itr_per_epoch=50,
    dag_check=1e-5,
    verbose_period=10,
)

# 2. Extract learned DAG edges: G[p, i, j] means i(t-p) -> j(t)
cols = list(df_std.columns)
with torch.no_grad():
    G_bin = (torch.sigmoid(best.G) >= 0.5).int().numpy()
    edges = [(cols[i], cols[j], p)
             for p in range(P) for i in range(d) for j in range(d) if G_bin[p, i, j]]
print(f"\n[LIN K={K}] {len(edges)} edges:")
for s, tgt, p in edges:
    print(f"  {s}(t-{p}) --> {tgt}(t)")

# 3. Extract deterministic MAP regimes (cleaner than noisy Gumbel best.intv_p)
with torch.no_grad():
    period_all = torch.arange(P - 1, len(X_t))
    x_val, x_inp = best.prepare_inputs(X_t, period_all)
    nll_table = best.Intvs.get_nll(x_val, x_inp)  # (T - P + 1, K)
    e_hat = pd.Series(nll_table.argmin(1).numpy(), index=df_std.index[P - 1:], name='regime')
print("\nRegime counts:\n", e_hat.value_counts())

# 4. Extract changing-module probabilities (prob node j shifts mechanism in regime k)
Intvs = best.Intvs
with torch.no_grad():
    tr = torch.cat([torch.zeros(d, K, 1), Intvs.targets * Intvs.targets_mask], dim=2) + torch.diag(torch.ones(K))
    for j in range(d):
        for k in range(K):
            tr[j, k, :k + 1] = F.softmax(tr[j, k, :k + 1], dim=0)
    mod_shift = pd.DataFrame({f'Regime_{k}': tr[:, k, k].numpy() for k in range(1, K)}, index=cols).round(3)
print("\nModule shift probs (higher = equation shifts in that regime):\n", mod_shift)

from scipy.sparse.csgraph import connected_components

# 1. Run all three on df_std (repeat for df_exp_std)
lp_res = run_lpcmci_audit(df_std, n_clim=3, tau_max=3)
cd_res = run_cdans_audit(df_std, tau_max=3, alpha=0.05, ci_test="kci")
cols = list(df_std.columns)
d, n_clim = len(cols), 3
g_lp05 = lp_res[0.05]['graph']
P = min(G_bin.shape[0], g_lp05.shape[2])

cd_g = cd_res.graph
cd_lag = {(int(s), int(t), abs(int(l))) for s, t, l in cd_g.lagged_edges}
cd_c = np.asarray(cd_g.contemp_adj)

# 1. Cross-method edge consensus table
rows = []
for p in range(P):
    for i in range(d):
        for j in range(d):
            if p == 0 and i == j:
                continue
            in_lin = int(G_bin[p, i, j])
            lp_sym = g_lp05[i, j, p]
            in_lp = int(lp_sym != '' and lp_sym not in ('<--', '<-o', '<-x'))
            in_cd = int(cd_c[i, j] != 0) if p == 0 else int((i, j, p) in cd_lag)
            if in_lin or in_lp or in_cd:
                rows.append({
                    'Edge': f'{cols[i]}(t-{p})->{cols[j]}', 'lag': p,
                    'LIN': in_lin, 'LPCMCI': lp_sym or '.', 'CDANs': in_cd,
                    'Votes': in_lin + in_lp + in_cd
                })
edge_cmp = pd.DataFrame(rows).sort_values(['lag', 'Votes'], ascending=[True, False])
print("=== 1. Edge Consensus ===\n", edge_cmp.to_string(index=False))
print("LIN macro->climate violations:", int(G_bin[:, n_clim:, :n_clim].sum()))

# 2. Changing-module cross-check (LIN vs. CDANs)
cd_chg = {cols[x] if isinstance(x, (int, np.integer)) else x for x in cd_g.changing_modules}
mod_audit = mod_shift.copy()
mod_audit['CDANs_changing'] = [c in cd_chg for c in cols]
print("\n=== 2. Changing Modules ===\n", mod_audit.round(3))

# 3. Regime audit: crisis outliers, climate extremes & regime profiles
common_idx = e_hat.index.intersection(outlier_mask.index)
print("\n=== 3A. Regimes vs. Macro Outliers ===\n",
      pd.crosstab(e_hat.loc[common_idx], outlier_mask.loc[common_idx].any(axis=1), margins=True))

clim_ext = df_std.loc[e_hat.index, cols[:n_clim]].abs().max(axis=1) > 2.0
print("\n=== 3B. Regimes vs. Climate Extremes (>2 SD) ===\n",
      pd.crosstab(e_hat, clim_ext, margins=True))

print("\n=== 3C. Mean & Std by Regime ===\n",
      df_std.loc[e_hat.index].groupby(e_hat).agg(['mean', 'std']).round(2))

# 4. Step-4 Causal NF masks (A0, AL) + Lag-0 SCC blocks
A0, AL = G_bin[0].copy(), G_bin[1:P].copy()
ambig = ('o-o', '<->', 'x-x', 'o->', '<-o', 'x->', '<-x')
for i in range(d):
    for j in range(d):
        if i == j:
            continue
        if g_lp05[i, j, 0] in ambig:
            A0[i, j] = A0[j, i] = 1
        elif (A0[i, j] and cd_c[j, i]) or (A0[j, i] and cd_c[i, j]):
            A0[i, j] = A0[j, i] = 1
        elif g_lp05[i, j, 0] == '-->' and cd_c[i, j]:
            A0[i, j] = 1
A0[n_clim:, :n_clim] = 0
AL[:, n_clim:, :n_clim] = 0
np.fill_diagonal(A0, 0)

n_scc, labels = connected_components(A0, directed=True, connection='strong')
sccs = [[cols[i] for i in range(d) if labels[i] == c] for c in range(n_scc)]
print("\n=== 4. Step-4 Lag-0 SCC Blocks ===\n", sccs)

# import pickle
# with open('step3_core.pkl', 'wb') as f:
#     pickle.dump({
#         # Required for Steps 4 & 5
#         'df_std': df_core_std.copy(),
#         'cols': list(df_core_std.columns),
#         'macro_col': macro_cols_core.copy(),
#         'n_clim': 3,
#         'A0': A0,
#         'AL': AL,
#         'sccs': sccs,
#         'e_hat': e_hat,
#         'standardize_params': standardize_params,
#         'outlier_mask': outlier_mask,
#         # Saved for paper tables & reproducibility
#         'G_bin': G_bin,
#         'G_logits': best.G.detach().cpu().numpy(),
#         'edge_cmp': edge_cmp,
#         'mod_shift': mod_shift,
#         'mod_audit': mod_audit,
#         'lp_res': lp_res,
#         'cd_lag': cd_lag,
#         'cd_c': cd_c,
#         'cd_chg': cd_chg,
#         'lin_pth_path': save_path
#     }, f)

import pickle
with open('step3_core.pkl', 'rb') as f:  # change filename if saved as 'data.pkl'
    v = pickle.load(f)

df_core_std = v['df_std']
cols        = v['cols']
macro_col   = v['macro_col']
n_clim      = v['n_clim']
A0          = v['A0']
AL          = v['AL']
sccs        = v['sccs']
e_hat       = v['e_hat']

# Optional (needed for Step 5 / paper tables)
standardize_params = v.get('standardize_params')
outlier_mask       = v.get('outlier_mask')

#############################################

#############################################

import copy, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse.csgraph import connected_components

with open('step3_core.pkl', 'rb') as f:
    v = pickle.load(f)
df_core_std, cols, n_clim, A0, AL, e_hat = v['df_std'], v['cols'], v['n_clim'], v['A0'], v['AL'], v['e_hat']

def build_step4_masks(A0, AL, cols, n_clim=3, scc_perm=None):
    d = len(cols)
    A0 = np.asarray(A0, dtype=int).copy()
    np.fill_diagonal(A0, 0)
    A0[n_clim:, :n_clim] = 0
    n_scc, labels = connected_components(A0, directed=True, connection='strong')
    scc_adj = np.zeros((n_scc, n_scc), dtype=int)
    for i in range(d):
        for j in range(d):
            if A0[i, j] and labels[i] != labels[j]:
                scc_adj[labels[i], labels[j]] = 1
    in_deg = scc_adj.sum(axis=0).tolist()
    members = {c: [i for i in range(d) if labels[i] == c] for c in range(n_scc)}
    is_clim = {c: all(i < n_clim for i in members[c]) for c in range(n_scc)}
    ready = sorted([c for c in range(n_scc) if in_deg[c] == 0],
                   key=lambda c: (0 if is_clim[c] else 1, min(members[c])))
    order = []
    while ready:
        c = ready.pop(0)
        m = list(scc_perm[tuple(members[c])]) if (scc_perm and tuple(members[c]) in scc_perm) else members[c]
        order.extend(m)
        for nxt in range(n_scc):
            if scc_adj[c, nxt]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=lambda x: (0 if is_clim[x] else 1, min(members[x])))
    pos = {node: k for k, node in enumerate(order)}
    M0 = np.zeros((d, d), dtype=int)
    for i in range(d):
        for j in range(d):
            if i != j and A0[i, j] and pos[i] < pos[j]:
                M0[i, j] = 1
    ML = np.asarray(AL, dtype=int).copy()
    for l in range(ML.shape[0]):
        ML[l, :n_clim, n_clim:] = 1
        for j in range(n_clim, d):
            ML[l, j, j] = 1
        ML[l, n_clim:, :n_clim] = 0
    return order, M0, ML

class CausalAffineFlow(nn.Module):
    def __init__(self, order, M0, ML, n_clim=3, K=3, hidden=12,
                 nonlinear=True, heteroskedastic=True, use_regime=True, student_t=True):
        super().__init__()
        self.order, self.n_clim, self.K = list(order), n_clim, K
        self.d, self.P_lag = M0.shape[0], ML.shape[0]
        self.nonlinear, self.heteroskedastic = nonlinear, heteroskedastic
        self.use_regime, self.student_t = use_regime, student_t

        self.register_buffer('M0', torch.tensor(M0, dtype=torch.float32))
        self.register_buffer('ML', torch.tensor(ML.reshape(self.P_lag * self.d, self.d), dtype=torch.float32))

        in_dim = self.d + self.P_lag * self.d + K
        self.lin_t = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(self.d)])
        self.const_s = nn.Parameter(torch.zeros(self.d))
        self.lin_s = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(self.d)]) if heteroskedastic else None
        self.mlp_t = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            for _ in range(self.d)
        ]) if nonlinear else None
        self.mlp_s = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            for _ in range(self.d)
        ]) if (nonlinear and heteroskedastic) else None

        with torch.no_grad():
            for j in range(self.d):
                self.lin_t[j].weight[:, -K:].zero_()
                if self.lin_s is not None:
                    self.lin_s[j].weight.zero_(); self.lin_s[j].bias.zero_()
                if self.mlp_t is not None:
                    self.mlp_t[j][0].weight[:, -K:].zero_()
                    self.mlp_t[j][-1].weight.zero_(); self.mlp_t[j][-1].bias.zero_()
                if self.mlp_s is not None:
                    self.mlp_s[j][0].weight[:, -K:].zero_()
                    self.mlp_s[j][-1].weight.zero_(); self.mlp_s[j][-1].bias.zero_()

        self.raw_df = nn.Parameter(torch.full((self.d,), 5.5)) if student_t else None

    def df(self):
        return 2.5 + F.softplus(self.raw_df)

    def _node_params(self, j, y0, ylag, reg_oh):
        r_in = reg_oh if (self.use_regime and j >= self.n_clim) else torch.zeros_like(reg_oh)
        inp = torch.cat([y0 * self.M0[:, j], ylag * self.ML[:, j], r_in], dim=1)
        t_j = self.lin_t[j](inp).squeeze(-1)
        if self.nonlinear:
            t_j = t_j + self.mlp_t[j](inp).squeeze(-1)
        if self.heteroskedastic:
            ds = self.lin_s[j](inp).squeeze(-1) + (self.mlp_s[j](inp).squeeze(-1) if self.nonlinear else 0.0)
            s_j = (self.const_s[j] + 1.5 * torch.tanh(ds / 1.5)).clamp(-3.0, 2.0)
        else:
            s_j = self.const_s[j].expand(y0.size(0))
        return t_j, s_j

    def inverse(self, y0, ylag, reg_oh):
        eps_list, s_list = [], []
        for j in range(self.d):
            t_j, s_j = self._node_params(j, y0, ylag, reg_oh)
            eps_list.append((y0[:, j] - t_j) * torch.exp(-s_j))
            s_list.append(s_j)
        return torch.stack(eps_list, dim=1), torch.stack(s_list, dim=1)

    @torch.no_grad()
    def forward(self, eps, ylag, reg_oh):
        y = torch.zeros_like(eps)
        for j in self.order:
            t_j, s_j = self._node_params(j, y, ylag, reg_oh)
            y[:, j] = t_j + torch.exp(s_j) * eps[:, j]
        return y

    def nll(self, y0, ylag, reg_oh, macro_only=False):
        eps, log_s = self.inverse(y0, ylag, reg_oh)
        if self.student_t:
            nu = self.df().unsqueeze(0)
            nll_j = (
                torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0))
                + 0.5 * torch.log(nu * np.pi)
                + 0.5 * (nu + 1.0) * torch.log1p((eps ** 2) / nu)
                + log_s
            )
        else:
            nll_j = 0.5 * (np.log(2 * np.pi) + eps ** 2) + log_s
        return nll_j[:, self.n_clim:].sum(1).mean() if macro_only else nll_j.sum(1).mean()

def fit_flow(Y0, Ylag, reg_oh, order, M0, ML, n_clim=3, K=3, split_frac=0.8,
             epochs=600, lr=2e-3, wd=5e-2, patience=60, warmup=20, seed=42, init_from=None, **kwargs):
    torch.manual_seed(seed)
    sp = int(len(Y0) * split_frac)
    net = CausalAffineFlow(order, M0, ML, n_clim=n_clim, K=K, **kwargs)
    if init_from is not None:
        sd = net.state_dict()
        for k, val in init_from.state_dict().items():
            if k in sd and sd[k].shape == val.shape:
                sd[k] = val.clone()
        net.load_state_dict(sd)
        if net.use_regime and not init_from.use_regime:
            with torch.no_grad():
                for j in range(net.d):
                    net.lin_t[j].weight[:, -K:].zero_()
                    if net.lin_s is not None: net.lin_s[j].weight[:, -K:].zero_()
                    if net.mlp_t is not None: net.mlp_t[j][0].weight[:, -K:].zero_()
                    if net.mlp_s is not None: net.mlp_s[j][0].weight[:, -K:].zero_()

    decay = [p for p in net.parameters() if p.ndim >= 2]
    no_decay = [p for p in net.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': wd},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=lr)

    net.eval()
    with torch.no_grad():
        best_val = net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=True).item() if init_from is not None else np.inf
    best_state, wait, best_ep = copy.deepcopy(net.state_dict()), 0, 0

    for ep in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss = net.nll(Y0[:sp], Ylag[:sp], reg_oh[:sp])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()

        net.eval()
        with torch.no_grad():
            val_loss = net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=True).item()
        if val_loss < best_val - 1e-5:
            best_val, best_state, wait, best_ep = val_loss, copy.deepcopy(net.state_dict()), 0, ep
        elif ep >= warmup:
            wait += 1
            if wait >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        res = {
            'Train_Macro_NLL': round(net.nll(Y0[:sp], Ylag[:sp], reg_oh[:sp], macro_only=True).item(), 4),
            'Val_Macro_NLL':   round(net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=True).item(), 4),
            'Val_Total_NLL':   round(net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=False).item(), 4),
            'Best_Ep':         best_ep,
        }
    return net, res

# Run strictly nested Student-t horse race
P_lag = AL.shape[0]
order, M0, ML = build_step4_masks(A0, AL, cols, n_clim=n_clim)
idx = df_core_std.index[P_lag:].intersection(e_hat.index)
pos = df_core_std.index.get_indexer(idx)
X_all = df_core_std.to_numpy(float)
Y0 = torch.tensor(X_all[pos], dtype=torch.float32)
Ylag = torch.tensor(np.hstack([X_all[pos - l] for l in range(1, P_lag + 1)]), dtype=torch.float32)
K = int(e_hat.max()) + 1
reg_oh = F.one_hot(torch.tensor(e_hat.loc[idx].to_numpy(int), dtype=torch.long), num_classes=K).float()

specs = {
    'M1_Linear_VAR':       dict(nonlinear=False, heteroskedastic=False, use_regime=False, student_t=True),
    'M2_NL_Homosked':      dict(nonlinear=True,  heteroskedastic=False, use_regime=False, student_t=True),
    'M3_NL_Affine_Exp':    dict(nonlinear=True,  heteroskedastic=True,  use_regime=False, student_t=True),
    'M4_Regime_Affine_1A': dict(nonlinear=True,  heteroskedastic=True,  use_regime=True,  student_t=True),
}

flows, rows, prev = {}, [], None
for name, kw in specs.items():
    is_m1 = (prev is None)
    m, r = fit_flow(
        Y0, Ylag, reg_oh, order, M0, ML, n_clim=n_clim, K=K,
        epochs=800 if is_m1 else 600,
        lr=5e-3 if is_m1 else 2e-3,
        wd=1e-2 if is_m1 else 5e-2,
        warmup=100 if is_m1 else 20,
        patience=80 if is_m1 else 60,
        init_from=prev, **kw
    )
    flows[name], prev = m, m
    rows.append({'Model': name, **r})

cmp_df = pd.DataFrame(rows).set_index('Model')
print("=== Step 4 Model Comparison (Student-t, Lower NLL = Better) ===\n", cmp_df)

best_flow = flows['M4_Regime_Affine_1A']
with torch.no_grad():
    eps_hat, log_s_hat = best_flow.inverse(Y0, Ylag, reg_oh)
    recon_err = (best_flow.forward(eps_hat, Ylag, reg_oh) - Y0).abs().max().item()
    scale_df = pd.DataFrame(torch.exp(log_s_hat).numpy(), index=idx, columns=cols)
    dfs = pd.Series(best_flow.df().numpy(), index=cols).round(2)

print(f"\nMax invertibility error: {recon_err:.2e}")
print("\nStudent-t degrees of freedom (lower = heavier tails):\n", dfs[cols[n_clim:]])
print("\n=== Multiplicative Scale exp(s_j) Summary (Macro Block) ===")
print(scale_df[cols[n_clim:]].describe().loc[['mean', 'std', 'min', 'max']].round(3))

torch.save({
    'states': {k: m.state_dict() for k, m in flows.items()},
    'specs': specs, 'order': order, 'M0': M0, 'ML': ML,
    'cols': cols, 'n_clim': n_clim, 'K': K,
}, 'step4_core_flows.pt')




####################################################################
#                           STEP 5
####################################################################

import copy, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Load Step-1 Core scalers, Step-3 data, and Step-4 fitted flows
with open('data.pkl', 'rb') as f:
    std_core_ser = pickle.load(f)['core'][1]['std']
with open('step3_core.pkl', 'rb') as f:
    v3 = pickle.load(f)
ckpt = torch.load('step4_core_flows.pt', weights_only=False)

df_core_std, e_hat = v3['df_std'], v3['e_hat']
cols, n_clim, K = ckpt['cols'], ckpt['n_clim'], ckpt['K']
order, M0, ML = ckpt['order'], ckpt['M0'], ckpt['ML']
std_core = std_core_ser.loc[cols].to_numpy(float)
P_lag, d = ML.shape[0], len(cols)
idx_inc, idx_pce = cols.index('W875RX1'), cols.index('PCEPILFE')

class CausalAffineFlow(nn.Module):
    def __init__(self, order, M0, ML, n_clim=3, K=3, hidden=12,
                 nonlinear=True, heteroskedastic=True, use_regime=True, student_t=True):
        super().__init__()
        self.order, self.n_clim, self.K = list(order), n_clim, K
        self.d, self.P_lag = M0.shape[0], ML.shape[0]
        self.nonlinear, self.heteroskedastic = nonlinear, heteroskedastic
        self.use_regime, self.student_t = use_regime, student_t
        self.register_buffer('M0', torch.tensor(M0, dtype=torch.float32))
        self.register_buffer('ML', torch.tensor(ML.reshape(self.P_lag * self.d, self.d), dtype=torch.float32))
        in_dim = self.d + self.P_lag * self.d + K
        self.lin_t = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(self.d)])
        self.const_s = nn.Parameter(torch.zeros(self.d))
        self.lin_s = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(self.d)]) if heteroskedastic else None
        self.mlp_t = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)) for _ in range(self.d)
        ]) if nonlinear else None
        self.mlp_s = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)) for _ in range(self.d)
        ]) if (nonlinear and heteroskedastic) else None
        self.raw_df = nn.Parameter(torch.full((self.d,), 5.5)) if student_t else None

    def df(self): return 2.5 + F.softplus(self.raw_df)

    def _node_params(self, j, y0, ylag, reg_oh):
        r_in = reg_oh if (self.use_regime and j >= self.n_clim) else torch.zeros_like(reg_oh)
        inp = torch.cat([y0 * self.M0[:, j], ylag * self.ML[:, j], r_in], dim=1)
        t_j = self.lin_t[j](inp).squeeze(-1) + (self.mlp_t[j](inp).squeeze(-1) if self.nonlinear else 0.0)
        if self.heteroskedastic:
            ds = self.lin_s[j](inp).squeeze(-1) + (self.mlp_s[j](inp).squeeze(-1) if self.nonlinear else 0.0)
            s_j = (self.const_s[j] + 1.5 * torch.tanh(ds / 1.5)).clamp(-3.0, 2.0)
        else:
            s_j = self.const_s[j].expand(y0.size(0))
        return t_j, s_j

    def inverse(self, y0, ylag, reg_oh):
        eps, ls = [], []
        for j in range(self.d):
            t_j, s_j = self._node_params(j, y0, ylag, reg_oh)
            eps.append((y0[:, j] - t_j) * torch.exp(-s_j)); ls.append(s_j)
        return torch.stack(eps, 1), torch.stack(ls, 1)

    def nll(self, y0, ylag, reg_oh):
        eps, log_s = self.inverse(y0, ylag, reg_oh)
        nu = self.df().unsqueeze(0)
        return (torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0)) + 0.5 * torch.log(nu * np.pi)
                + 0.5 * (nu + 1.0) * torch.log1p((eps ** 2) / nu) + log_s).sum(1).mean()

flows = {}
for name, kw in ckpt['specs'].items():
    m = CausalAffineFlow(order, M0, ML, n_clim=n_clim, K=K, **kw)
    m.load_state_dict(ckpt['states'][name]); m.eval()
    flows[name] = m

idx = df_core_std.index[P_lag:].intersection(e_hat.index)
pos = df_core_std.index.get_indexer(idx)
X_all = df_core_std.to_numpy(float)
Y0 = torch.tensor(X_all[pos], dtype=torch.float32)
Ylag = torch.tensor(np.hstack([X_all[pos - l] for l in range(1, P_lag + 1)]), dtype=torch.float32)
reg_oh = F.one_hot(torch.tensor(e_hat.loc[idx].to_numpy(int), dtype=torch.long), num_classes=K).float()

# 2. Paired Monte Carlo Interventional IRF (Mean + % Change in exp(s_j))
@torch.no_grad()
def _step(flow, eps, ylag, reg, shock_idx=None, delta=0.0):
    y, ls = torch.zeros_like(eps), torch.zeros_like(eps)
    for j in flow.order:
        t_j, s_j = flow._node_params(j, y, ylag, reg)
        ls[:, j] = s_j
        y[:, j] = (t_j + delta) if (shock_idx is not None and j == shock_idx) else (t_j + torch.exp(s_j) * eps[:, j])
    return y, ls

@torch.no_grad()
def compute_irf(flow, Y0, Ylag, reg_oh, shock_idx, delta=1.0, H=18, n_mc=10, fixed_regime=None, seed=42):
    torch.manual_seed(seed)
    eps_hat, _ = flow.inverse(Y0, Ylag, reg_oh)
    N = len(Y0)
    ylag_b = Ylag.repeat(n_mc, 1)
    ylag_s = ylag_b.clone()
    N_sim = ylag_b.size(0)
    if fixed_regime is None:
        reg_sim = reg_oh.repeat(n_mc, 1)
    else:
        reg_sim = F.one_hot(torch.full((N_sim,), fixed_regime, dtype=torch.long), num_classes=K).float()

    # Empirical residual draws (common random numbers across baseline & shock)
    draw_idx = torch.randint(0, N, (H + 1, N_sim, d))
    E = torch.stack([eps_hat[draw_idx[:, :, j], j] for j in range(d)], dim=-1)

    mean_irf, vol_pct = np.zeros((H + 1, d)), np.zeros((H + 1, d))
    for h in range(H + 1):
        si = shock_idx if h == 0 else None
        y_b, ls_b = _step(flow, E[h], ylag_b, reg_sim, shock_idx=si, delta=0.0)
        y_s, ls_s = _step(flow, E[h], ylag_s, reg_sim, shock_idx=si, delta=delta)
        mean_irf[h] = (y_s - y_b).mean(0).numpy()
        vol_pct[h] = ((torch.exp(ls_s - ls_b) - 1.0) * 100.0).mean(0).numpy()
        ylag_b = torch.cat([y_b, ylag_b[:, :-d]], dim=1)
        ylag_s = torch.cat([y_s, ylag_s[:, :-d]], dim=1)

    # Un-scale to natural units; cumsum W875RX1 (% income level) & PCEPILFE (inflation pp)
    nat = mean_irf * std_core
    nat[:, idx_inc] = np.cumsum(nat[:, idx_inc])
    nat[:, idx_pce] = np.cumsum(nat[:, idx_pce])
    return pd.DataFrame(nat, columns=cols), pd.DataFrame(vol_pct, columns=cols)

# 3. Run sign/size asymmetry + volatility check on M3 (and M1 linear benchmark)
H = 18
macro_cols = cols[n_clim:]
print("=== A. M3 Peak Mean IRF (Natural Units: Inc %, Infl pp, EBP, Unc) & Peak Vol Shift (% exp(s_j)) ===")
summary = []
irf_store = {}
for c_idx, cname in enumerate(cols[:n_clim]):
    for delta in (1.0, -1.0, 2.0, -2.0):
        m_df, v_df = compute_irf(flows['M3_NL_Affine_Exp'], Y0, Ylag, reg_oh, c_idx, delta=delta, H=H)
        irf_store[(cname, delta)] = (m_df, v_df)
    m_lin, _ = compute_irf(flows['M1_Linear_VAR'], Y0, Ylag, reg_oh, c_idx, delta=1.0, H=H)
    m1p, v1p = irf_store[(cname, 1.0)]
    m1n, _   = irf_store[(cname, -1.0)]
    m2p, v2p = irf_store[(cname, 2.0)]
    for mc in macro_cols:
        pk = m2p[mc].abs().idxmax()
        summary.append({
            'Shock': cname, 'Response': mc, 'Peak_h': pk,
            'M1_+1s': round(m_lin.loc[pk, mc], 4),
            'M3_+1s': round(m1p.loc[pk, mc], 4),
            'M3_-1s': round(m1n.loc[pk, mc], 4),
            'M3_+2s/2': round(m2p.loc[pk, mc] / 2.0, 4),
            'Vol_%_+2s': round(v2p[mc].iloc[v2p[mc].abs().idxmax()], 2),
            'Vol_Peak_h': int(v2p[mc].abs().idxmax()),
        })
print(pd.DataFrame(summary).to_string(index=False))

# Regime-conditional check from M4 (+2s shock, peak horizon from above)
print("\n=== B. M4 Regime-Conditional Mean & Vol Response to +2s T90 (h=0,2,6) ===")
for r in range(K):
    mr, vr = compute_irf(flows['M4_Regime_Affine_1A'], Y0, Ylag, reg_oh, 0, delta=2.0, H=6, fixed_regime=r)
    print(f"\nRegime {r} Mean (h=0,2,6):\n", mr.loc[[0, 2, 6], macro_cols].round(4))
    print(f"Regime {r} Vol % (h=0,2,6):\n", vr.loc[[0, 2, 6], macro_cols].round(2))

# 4. Kolesar & Plagborg-Moller (2025) Implied Weight Function Audit + Linear LP Sign Check
trapz = getattr(np, 'trapezoid', np.trapezoid)
print("\n=== C. Kolesar & Plagborg-Moller Implied Weight Function omega_X(x) ===")
w_rows = []
for cname in cols[:n_clim]:
    x = df_core_std[cname].to_numpy(float)
    xc, vx = x - x.mean(), np.var(x)
    grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 400)
    w = np.array([np.mean((x >= g) * xc) / vx for g in grid])
    w_rows.append({
        'Shock': cname,
        'Integral': round(float(trapz(w, grid)), 4),
        'Pos_Share': round(float(trapz(w[grid >= 0], grid[grid >= 0])), 3),
        'Tail_|x|>1.5': round(float(trapz(w[grid >= 1.5], grid[grid >= 1.5])
                                    + trapz(w[grid <= -1.5], grid[grid <= -1.5])), 3),
        'Skew': round(float(pd.Series(x).skew()), 3),
    })
print(pd.DataFrame(w_rows).set_index('Shock'))

# 5. Moving-Block Bootstrap Simultaneous 90% sup-t Bands on M3 (B=30 fast; set B=200 for paper)
def sup_t_m3(shock_idx, delta=2.0, H=12, B=30, block=12, epochs=80, seed=42):
    rng = np.random.default_rng(seed)
    N = len(Y0)
    base_state = copy.deepcopy(flows['M3_NL_Affine_Exp'].state_dict())
    pt_m, pt_v = compute_irf(flows['M3_NL_Affine_Exp'], Y0, Ylag, reg_oh, shock_idx, delta=delta, H=H, n_mc=6)
    bm, bv = np.zeros((B, H + 1, d)), np.zeros((B, H + 1, d))

    for b in range(B):
        starts = rng.integers(0, N - block + 1, size=int(np.ceil(N / block)))
        bidx = torch.tensor(np.concatenate([np.arange(s, s + block) for s in starts])[:N], dtype=torch.long)
        net = CausalAffineFlow(order, M0, ML, n_clim=n_clim, K=K, **ckpt['specs']['M3_NL_Affine_Exp'])
        net.load_state_dict(base_state)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-2)
        net.train()
        for _ in range(epochs):
            opt.zero_grad(); net.nll(Y0[bidx], Ylag[bidx], reg_oh[bidx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        net.eval()
        m_b, v_b = compute_irf(net, Y0[bidx], Ylag[bidx], reg_oh[bidx], shock_idx, delta=delta, H=H, n_mc=4, seed=seed+b)
        bm[b], bv[b] = m_b.to_numpy(), v_b.to_numpy()

    def _bands(pt, draws):
        se = draws.std(axis=0, ddof=1)
        out = {}
        for j, mc in zip(range(n_clim, d), macro_cols):
            tmax = np.max(np.abs(draws[:, :, j] - draws[:, :, j].mean(0)) / (se[:, j] + 1e-8), axis=1)
            c90 = float(np.quantile(tmax, 0.90))
            lo, hi = pt[:, j] - c90 * se[:, j], pt[:, j] + c90 * se[:, j]
            sig_h = [int(h) for h in range(H + 1) if lo[h] > 0 or hi[h] < 0]
            out[mc] = {'c90': round(c90, 2), 'sig_horizons': sig_h, 'peak_pt': round(float(pt[np.argmax(np.abs(pt[:, j])), j]), 4)}
        return pd.DataFrame(out).T

    return _bands(pt_m.to_numpy(), bm), _bands(pt_v.to_numpy(), bv)

print("\n=== D. Simultaneous 90% sup-t Significance (M3, +2s T90 Shock, B=30) ===")
bm_res, bv_res = sup_t_m3(shock_idx=0, delta=2.0, H=12, B=30)
print("Mean IRF sup-t:\n", bm_res)
print("Volatility (% exp(s_j)) sup-t:\n", bv_res)
















import copy, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Load Core scalers, Step-3 data, and Step-4 masks
with open('data.pkl', 'rb') as f:
    std_core_ser = pickle.load(f)['core'][1]['std']
with open('step3_core.pkl', 'rb') as f:
    v3 = pickle.load(f)
ckpt = torch.load('step4_core_flows.pt', weights_only=False)

df_core_std, e_hat = v3['df_std'], v3['e_hat']
cols, n_clim, K = ckpt['cols'], ckpt['n_clim'], ckpt['K']
order, M0, ML = ckpt['order'], ckpt['M0'], ckpt['ML']
std_core = std_core_ser.loc[cols].to_numpy(float)
P_lag, d = ML.shape[0], len(cols)
macro_cols = cols[n_clim:]
idx_inc, idx_pce = cols.index('W875RX1'), cols.index('PCEPILFE')

idx = df_core_std.index[P_lag:].intersection(e_hat.index)
pos = df_core_std.index.get_indexer(idx)
X_all = df_core_std.to_numpy(float)
Y0 = torch.tensor(X_all[pos], dtype=torch.float32)
Ylag = torch.tensor(np.hstack([X_all[pos - l] for l in range(1, P_lag + 1)]), dtype=torch.float32)
reg_oh = F.one_hot(torch.tensor(e_hat.loc[idx].to_numpy(int), dtype=torch.long), num_classes=K).float()

# 2. Upgraded Flow: Strictly Nested M1 -> M3 -> M3B (Tail Hinges) -> M4 (Regime Slopes)
class CausalFlowV2(nn.Module):
    def __init__(self, order, M0, ML, n_clim=3, K=3, hidden=12, tau=1.0,
                 nonlinear=True, heteroskedastic=True, use_hinges=False, use_regime=False):
        super().__init__()
        self.order, self.n_clim, self.K, self.tau = list(order), n_clim, K, tau
        self.d, self.P_lag = M0.shape[0], ML.shape[0]
        self.nonlinear, self.heteroskedastic = nonlinear, heteroskedastic
        self.use_hinges, self.use_regime = use_hinges, use_regime

        self.register_buffer('M0', torch.tensor(M0, dtype=torch.float32))
        self.register_buffer('ML', torch.tensor(ML.reshape(self.P_lag * self.d, self.d), dtype=torch.float32))

        base_dim = self.d * (1 + self.P_lag)
        hinge_dim = 2 * self.n_clim * (1 + self.P_lag)

        self.lin_t = nn.ModuleList([nn.Linear(base_dim, 1) for _ in range(self.d)])
        self.const_s = nn.Parameter(torch.zeros(self.d))
        self.lin_s = nn.ModuleList([nn.Linear(base_dim, 1) for _ in range(self.d)]) if heteroskedastic else None
        self.mlp_t = nn.ModuleList([
            nn.Sequential(nn.Linear(base_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)) for _ in range(self.d)
        ]) if nonlinear else None
        self.mlp_s = nn.ModuleList([
            nn.Sequential(nn.Linear(base_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)) for _ in range(self.d)
        ]) if (nonlinear and heteroskedastic) else None

        self.hinge_t = nn.ModuleList([nn.Linear(hinge_dim, 1) for _ in range(self.d)]) if use_hinges else None
        self.hinge_s = nn.ModuleList([nn.Linear(hinge_dim, 1) for _ in range(self.d)]) if (use_hinges and heteroskedastic) else None
        self.reg_lin_t = nn.ModuleList([nn.Linear(base_dim, K) for _ in range(self.d)]) if use_regime else None
        self.reg_lin_s = nn.ModuleList([nn.Linear(base_dim, K) for _ in range(self.d)]) if (use_regime and heteroskedastic) else None
        self.raw_df = nn.Parameter(torch.full((self.d,), 5.5))

        # Zero-init incremental heads so every model starts at its nested parent's exact optimum
        with torch.no_grad():
            for j in range(self.d):
                for mod in (self.lin_s, self.hinge_t, self.hinge_s, self.reg_lin_t, self.reg_lin_s):
                    if mod is not None:
                        mod[j].weight.zero_(); mod[j].bias.zero_()
                for mlp in (self.mlp_t, self.mlp_s):
                    if mlp is not None:
                        mlp[j][-1].weight.zero_(); mlp[j][-1].bias.zero_()

    def df(self): return 2.5 + F.softplus(self.raw_df)

    def _node_params(self, j, y0, ylag, reg_oh):
        N = y0.size(0)
        y0_m, yl_m = y0 * self.M0[:, j], ylag * self.ML[:, j]
        x_base = torch.cat([y0_m, yl_m], dim=1)

        if self.use_hinges and j >= self.n_clim:
            c0 = y0_m[:, :self.n_clim]
            cl = yl_m.reshape(N, self.P_lag, self.d)[:, :, :self.n_clim].reshape(N, self.P_lag * self.n_clim)
            c_all = torch.cat([c0, cl], dim=1)
            h_c = torch.cat([F.relu(c_all - self.tau), F.relu(-c_all - self.tau)], dim=1)
        else:
            h_c = None

        t_j = self.lin_t[j](x_base).squeeze(-1)
        if self.nonlinear: t_j = t_j + self.mlp_t[j](x_base).squeeze(-1)
        if h_c is not None: t_j = t_j + self.hinge_t[j](h_c).squeeze(-1)
        if self.use_regime and j >= self.n_clim:
            t_j = t_j + (self.reg_lin_t[j](x_base) * reg_oh).sum(dim=1)

        if self.heteroskedastic:
            ds = self.lin_s[j](x_base).squeeze(-1)
            if self.nonlinear: ds = ds + self.mlp_s[j](x_base).squeeze(-1)
            if h_c is not None: ds = ds + self.hinge_s[j](h_c).squeeze(-1)
            if self.use_regime and j >= self.n_clim:
                ds = ds + (self.reg_lin_s[j](x_base) * reg_oh).sum(dim=1)
            s_j = (self.const_s[j] + 1.5 * torch.tanh(ds / 1.5)).clamp(-3.0, 2.0)
        else:
            s_j = self.const_s[j].expand(N)
        return t_j, s_j

    def inverse(self, y0, ylag, reg_oh):
        eps, ls = [], []
        for j in range(self.d):
            t_j, s_j = self._node_params(j, y0, ylag, reg_oh)
            eps.append((y0[:, j] - t_j) * torch.exp(-s_j)); ls.append(s_j)
        return torch.stack(eps, 1), torch.stack(ls, 1)

    def nll(self, y0, ylag, reg_oh, macro_only=False):
        eps, log_s = self.inverse(y0, ylag, reg_oh)
        nu = self.df().unsqueeze(0)
        nll_j = (torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0)) + 0.5 * torch.log(nu * np.pi)
                 + 0.5 * (nu + 1.0) * torch.log1p((eps ** 2) / nu) + log_s)
        return nll_j[:, self.n_clim:].sum(1).mean() if macro_only else nll_j.sum(1).mean()

def fit_v2(Y0, Ylag, reg_oh, split_frac=0.8, epochs=600, lr=2e-3, wd=5e-2, wd_hinge=2e-2,
           wd_reg=0.15, patience=60, warmup=20, seed=42, init_from=None, **kwargs):
    torch.manual_seed(seed)
    sp = int(len(Y0) * split_frac)
    net = CausalFlowV2(order, M0, ML, n_clim=n_clim, K=K, **kwargs)
    if init_from is not None:
        sd = net.state_dict()
        for k, val in init_from.state_dict().items():
            if k in sd and sd[k].shape == val.shape:
                sd[k] = val.clone()
        net.load_state_dict(sd)

    g_base, g_hinge, g_reg, g_no = [], [], [], []
    for name, p in net.named_parameters():
        if p.ndim < 2: g_no.append(p)
        elif 'reg_lin' in name: g_reg.append(p)
        elif 'hinge' in name: g_hinge.append(p)
        else: g_base.append(p)
    opt = torch.optim.AdamW([
        {'params': g_base, 'weight_decay': wd},
        {'params': g_hinge, 'weight_decay': wd_hinge},
        {'params': g_reg, 'weight_decay': wd_reg},
        {'params': g_no, 'weight_decay': 0.0},
    ], lr=lr)

    net.eval()
    with torch.no_grad():
        best_val = net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=True).item() if init_from is not None else np.inf
    best_state, wait, best_ep = copy.deepcopy(net.state_dict()), 0, 0

    for ep in range(1, epochs + 1):
        net.train(); opt.zero_grad()
        net.nll(Y0[:sp], Ylag[:sp], reg_oh[:sp]).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=True).item()
        if val_loss < best_val - 1e-5:
            best_val, best_state, wait, best_ep = val_loss, copy.deepcopy(net.state_dict()), 0, ep
        elif ep >= warmup:
            wait += 1
            if wait >= patience: break

    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        res = {
            'Train_Macro_NLL': round(net.nll(Y0[:sp], Ylag[:sp], reg_oh[:sp], macro_only=True).item(), 4),
            'Val_Macro_NLL':   round(net.nll(Y0[sp:], Ylag[sp:], reg_oh[sp:], macro_only=True).item(), 4),
            'Best_Ep':         best_ep,
        }
    return net, res

specs = {
    'M1_Linear_VAR':   dict(nonlinear=False, heteroskedastic=False, use_hinges=False, use_regime=False),
    'M3_NL_Affine':    dict(nonlinear=True,  heteroskedastic=True,  use_hinges=False, use_regime=False),
    'M3B_Hinge_1B':    dict(nonlinear=True,  heteroskedastic=True,  use_hinges=True,  use_regime=False),
    'M4_Regime_Slope': dict(nonlinear=True,  heteroskedastic=True,  use_hinges=True,  use_regime=True),
}

flows, rows, prev = {}, [], None
for name, kw in specs.items():
    is_m1 = (prev is None)
    m, r = fit_v2(Y0, Ylag, reg_oh, epochs=1500 if is_m1 else 600,
                  lr=5e-3 if is_m1 else 2e-3, wd=1e-2 if is_m1 else 5e-2,
                  warmup=100 if is_m1 else 20, init_from=prev, **kw)
    flows[name], prev = m, m
    rows.append({'Model': name, **r})

print("=== 1. Upgraded Model Comparison (Lower Val NLL = Better) ===")
print(pd.DataFrame(rows).set_index('Model'))

# 3. Interventional IRF Helper
@torch.no_grad()
def compute_irf(flow, Y0, Ylag, reg_oh, shock_idx, delta=1.0, H=12, n_mc=10, fixed_regime=None, seed=42):
    torch.manual_seed(seed)
    eps_hat, _ = flow.inverse(Y0, Ylag, reg_oh)
    N = len(Y0)
    ylag_b = Ylag.repeat(n_mc, 1); ylag_s = ylag_b.clone()
    N_sim = ylag_b.size(0)
    reg_sim = (reg_oh.repeat(n_mc, 1) if fixed_regime is None
               else F.one_hot(torch.full((N_sim,), fixed_regime, dtype=torch.long), num_classes=K).float())
    draw_idx = torch.randint(0, N, (H + 1, N_sim, d))
    E = torch.stack([eps_hat[draw_idx[:, :, j], j] for j in range(d)], dim=-1)

    mean_irf, vol_pct = np.zeros((H + 1, d)), np.zeros((H + 1, d))
    for h in range(H + 1):
        yb, lsb, ys, lss = torch.zeros(N_sim, d), torch.zeros(N_sim, d), torch.zeros(N_sim, d), torch.zeros(N_sim, d)
        for j in flow.order:
            tb, sb = flow._node_params(j, yb, ylag_b, reg_sim)
            ts, ss = flow._node_params(j, ys, ylag_s, reg_sim)
            lsb[:, j], lss[:, j] = sb, ss
            yb[:, j] = tb if (h == 0 and j == shock_idx) else (tb + torch.exp(sb) * E[h, :, j])
            ys[:, j] = (ts + delta) if (h == 0 and j == shock_idx) else (ts + torch.exp(ss) * E[h, :, j])
        mean_irf[h] = (ys - yb).mean(0).numpy()
        vol_pct[h] = ((torch.exp(lss - lsb) - 1.0) * 100.0).mean(0).numpy()
        ylag_b = torch.cat([yb, ylag_b[:, :-d]], dim=1)
        ylag_s = torch.cat([ys, ylag_s[:, :-d]], dim=1)

    nat = mean_irf * std_core
    nat[:, idx_inc] = np.cumsum(nat[:, idx_inc])
    nat[:, idx_pce] = np.cumsum(nat[:, idx_pce])
    return pd.DataFrame(nat, columns=cols), pd.DataFrame(vol_pct, columns=cols)

# 4. Asymmetry Check on M3B (+1s, -1s, +2s/2, -2s/2 & +-2s Vol %)
print("\n=== 2. M3B_Hinge_1B Sign/Size Asymmetry & Tail Volatility (h=0..12) ===")
asym_rows = []
for c_idx, cname in enumerate(cols[:n_clim]):
    m1p, _   = compute_irf(flows['M3B_Hinge_1B'], Y0, Ylag, reg_oh, c_idx, delta=1.0)
    m1n, _   = compute_irf(flows['M3B_Hinge_1B'], Y0, Ylag, reg_oh, c_idx, delta=-1.0)
    m2p, v2p = compute_irf(flows['M3B_Hinge_1B'], Y0, Ylag, reg_oh, c_idx, delta=2.0)
    m2n, v2n = compute_irf(flows['M3B_Hinge_1B'], Y0, Ylag, reg_oh, c_idx, delta=-2.0)
    for mc in macro_cols:
        pk = m2p[mc].abs().idxmax()
        asym_rows.append({
            'Shock': cname, 'Resp': mc, 'h': pk,
            '+1s': round(m1p.loc[pk, mc], 4), '-1s': round(m1n.loc[pk, mc], 4),
            '+2s/2': round(m2p.loc[pk, mc] / 2, 4), '-2s/2': round(m2n.loc[pk, mc] / 2, 4),
            'Vol_+2s%': round(v2p[mc].iloc[v2p[mc].abs().idxmax()], 1),
            'Vol_-2s%': round(v2n[mc].iloc[v2n[mc].abs().idxmax()], 1),
        })
print(pd.DataFrame(asym_rows).to_string(index=False))

# 5. Regime-Slope Divergence Check on M4 (+2s T90, +2s Rx5Day, -2s zndx at h=0,2,6)
shocks = [(0, 2.0, 'T90_+2s'), (1, 2.0, 'Rx5Day_+2s'), (2, -2.0, 'zndx_-2s_drought')]
print("\n=== 3. M4_Regime_Slope: Peak Response by Regime (Mean | Vol %) ===")
for c_idx, delta, label in shocks:
    r_rows = []
    for r in range(K):
        mr, vr = compute_irf(flows['M4_Regime_Slope'], Y0, Ylag, reg_oh, c_idx, delta=delta, H=6, fixed_regime=r)
        row = {'Regime': r}
        for mc in macro_cols:
            pm = mr[mc].iloc[mr[mc].abs().idxmax()]
            pv = vr[mc].iloc[vr[mc].abs().idxmax()]
            row[mc] = f"{pm:+.4f} | {pv:+.1f}%"
        r_rows.append(row)
    print(f"\n[{label}]\n", pd.DataFrame(r_rows).set_index('Regime').to_string())

# 6. Simultaneous 90% sup-t Bands Across ALL 3 Adverse Shocks (M3B, B=30; single bootstrap loop)
def sup_t_all(model_name='M3B_Hinge_1B', H=12, B=30, block=12, epochs=80, seed=42):
    rng = np.random.default_rng(seed)
    N = len(Y0)
    base_state = copy.deepcopy(flows[model_name].state_dict())
    pts = {lbl: compute_irf(flows[model_name], Y0, Ylag, reg_oh, ci, delta=dl, H=H, n_mc=6)
           for ci, dl, lbl in shocks}
    bm = {lbl: np.zeros((B, H + 1, d)) for _, _, lbl in shocks}
    bv = {lbl: np.zeros((B, H + 1, d)) for _, _, lbl in shocks}

    for b in range(B):
        starts = rng.integers(0, N - block + 1, size=int(np.ceil(N / block)))
        bidx = torch.tensor(np.concatenate([np.arange(s, s + block) for s in starts])[:N], dtype=torch.long)
        net = CausalFlowV2(order, M0, ML, n_clim=n_clim, K=K, **specs[model_name])
        net.load_state_dict(base_state)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=3e-2)
        net.train()
        for _ in range(epochs):
            opt.zero_grad(); net.nll(Y0[bidx], Ylag[bidx], reg_oh[bidx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        net.eval()
        for ci, dl, lbl in shocks:
            mb, vb = compute_irf(net, Y0[bidx], Ylag[bidx], reg_oh[bidx], ci, delta=dl, H=H, n_mc=4, seed=seed + b)
            bm[lbl][b], bv[lbl][b] = mb.to_numpy(), vb.to_numpy()

    out_rows = []
    for _, _, lbl in shocks:
        pt_m, pt_v = pts[lbl][0].to_numpy(), pts[lbl][1].to_numpy()
        for kind, pt, dr in (('Mean', pt_m, bm[lbl]), ('Vol%', pt_v, bv[lbl])):
            se = dr.std(axis=0, ddof=1)
            for j, mc in zip(range(n_clim, d), macro_cols):
                tmax = np.max(np.abs(dr[:, :, j] - dr[:, :, j].mean(0)) / (se[:, j] + 1e-8), axis=1)
                c90 = float(np.quantile(tmax, 0.90))
                lo, hi = pt[:, j] - c90 * se[:, j], pt[:, j] + c90 * se[:, j]
                sig = [int(h) for h in range(H + 1) if lo[h] > 0 or hi[h] < 0]
                pk_h = int(np.argmax(np.abs(pt[:, j])))
                out_rows.append({'Shock': lbl, 'Type': kind, 'Resp': mc, 'Peak_h': pk_h,
                                 'Peak': round(float(pt[pk_h, j]), 4), 'c90': round(c90, 2), 'Sig_h': sig})
    return pd.DataFrame(out_rows), pts, bm, bv

print("\n=== 4. Simultaneous 90% sup-t Significance (M3B, All 3 Adverse Shocks, B=30) ===")
sup_df, pts, bm, bv = sup_t_all('M3B_Hinge_1B', H=12, B=30)
print(sup_df.to_string(index=False))

torch.save({
    'states': {k: m.state_dict() for k, m in flows.items()},
    'specs': specs, 'order': order, 'M0': M0, 'ML': ML,
    'cols': cols, 'n_clim': n_clim, 'K': K,
}, 'step4b_core_flows.pt')


import numpy as np
import matplotlib.pyplot as plt

H = pts[shocks[0][2]][0].shape[0] - 1
horizons = np.arange(H + 1)

shock_titles = {
    'T90_+2s':          r'Extreme Heat ($+2\sigma$ T90)',
    'Rx5Day_+2s':       r'Heavy Rain ($+2\sigma$ Rx5Day)',
    'zndx_-2s_drought': r'Severe Drought ($-2\sigma$ zndx)',
}
resp_titles = {
    'W875RX1':  'Real Income (cum. %)',
    'PCEPILFE': 'Core PCE Infl. (pp)',
    'ebp':      'Excess Bond Prem. (pp)',
    'macro_h1': 'Macro Uncertainty',
}

# Linear M1 benchmark paths on the exact same shocks & horizon
m1_pts = {
    lbl: compute_irf(flows['M1_Linear_VAR'], Y0, Ylag, reg_oh, ci, delta=dl, H=H, n_mc=6)[0].to_numpy()
    for ci, dl, lbl in shocks
}

def plot_irf_grid(kind, filename, title):
    fig, axes = plt.subplots(len(shocks), len(macro_cols), figsize=(13, 8.2), sharex=True)
    for r, (_, _, lbl) in enumerate(shocks):
        pt = pts[lbl][0 if kind == 'mean' else 1].to_numpy()
        dr = bm[lbl] if kind == 'mean' else bv[lbl]
        se = dr.std(axis=0, ddof=1)

        for c, mc in enumerate(macro_cols):
            ax = axes[r, c]
            j = cols.index(mc)
            tmax = np.max(np.abs(dr[:, :, j] - dr[:, :, j].mean(0)) / (se[:, j] + 1e-8), axis=1)
            c90 = float(np.quantile(tmax, 0.90))

            color = '#1A73E8' if kind == 'mean' else '#00897B'
            ax.fill_between(horizons, pt[:, j] - c90 * se[:, j], pt[:, j] + c90 * se[:, j],
                            color=color, alpha=0.16, label='90% sup-t band' if (r == 0 and c == 0) else None)
            ax.fill_between(horizons, pt[:, j] - 1.645 * se[:, j], pt[:, j] + 1.645 * se[:, j],
                            color=color, alpha=0.30, label='90% pointwise' if (r == 0 and c == 0) else None)
            ax.plot(horizons, pt[:, j], color=color, lw=2.0,
                    label='M3B Nonlinear Flow' if (r == 0 and c == 0) else None)

            if kind == 'mean':
                ax.plot(horizons, m1_pts[lbl][:, j], color='#D93025', lw=1.4, ls='--',
                        label='M1 Linear VAR' if (r == 0 and c == 0) else None)

            ax.axhline(0.0, color='black', lw=0.8, ls=':')
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xticks(range(0, H + 1, 3))
            if r == 0:
                ax.set_title(resp_titles[mc] if kind == 'mean' else f"{mc} Vol (%)",
                             fontsize=10.5, fontweight='bold')
            if c == 0:
                ax.set_ylabel(shock_titles[lbl], fontsize=9.5, fontweight='bold')
            if r == len(shocks) - 1:
                ax.set_xlabel('Months ($h$)', fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(title, fontsize=12.5, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

# Figure 1 & Figure 2
plot_irf_grid('mean', 'fig1_mean_irfs.png', 'Core U.S. Mean IRFs to Acute Climate Extremes (M3B vs. Linear M1)')
plot_irf_grid('vol',  'fig2_vol_irfs.png',  r'Core U.S. Multiplicative Volatility IRFs (% Change in $\exp(s_j)$, M3B)')

# Figure 3: Kolesar & Plagborg-Moller (2025) Implied Weight Functions
trapz = getattr(np, 'trapezoid', np.trapezoid)
fig, axes = plt.subplots(1, n_clim, figsize=(11.5, 3.3), sharey=True)
for i, (ax, cname) in enumerate(zip(axes, cols[:n_clim])):
    x = df_core_std[cname].to_numpy(float)
    xc, vx = x - x.mean(), np.var(x)
    grid = np.linspace(x.min() - 0.3, x.max() + 0.3, 400)
    w = np.array([np.mean((x >= g) * xc) / vx for g in grid])
    pos_share = float(trapz(w[grid >= 0], grid[grid >= 0]))

    ax.hist(x, bins=26, density=True, color='#B0BEC5', alpha=0.45, label='Shock density' if i == 0 else None)
    ax.plot(grid, w, color='#1A73E8', lw=2.0, label=r'Linear weight $\hat{\omega}_X(x)$' if i == 0 else None)
    ax.axvline(-1.0, color='#D93025', lw=1.0, ls='--', alpha=0.75, label=r'Hinge $\pm 1\sigma$' if i == 0 else None)
    ax.axvline(1.0, color='#D93025', lw=1.0, ls='--', alpha=0.75)
    ax.axvline(0.0, color='black', lw=0.7, ls=':')
    ax.set_title(f"{cname} (Pos. share = {pos_share:.2f})", fontsize=10.5, fontweight='bold')
    ax.set_xlabel('Standardized Shock ($x$)', fontsize=9.5)
    ax.spines[['top', 'right']].set_visible(False)

axes[0].set_ylabel('Weight / Density', fontsize=9.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.96))
fig.suptitle('Kolesár–Plagborg-Møller Implied Linear Weights vs. Empirical Shock Densities',
             fontsize=11.5, fontweight='bold', y=1.02)
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig('fig3_kpm_weights.png', dpi=300, bbox_inches='tight')
plt.show()