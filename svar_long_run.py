import warnings, pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

lr_cols = [
    'co2', 'global_land_ocean_anomaly', 'us_tavg_anomaly_long', 'pdsi',
    'W875RX1', 'PCEPILFE', 'ACMRNY10', 'ACMTP10'
]

meta_data = pd.read_csv('macro_climate_data.csv', index_col=0, parse_dates=True).asfreq('MS')

def valid_slice(df):
    s = df.loc[df.dropna().index.min():]
    return s[s.isna().any(axis=1).cumsum() == 0]

yl = valid_slice(meta_data[lr_cols])
print(f"Sample span: {yl.index.min().date()} to {yl.index.max().date()} (N = {len(yl)} months)")

# 1. Level transforms (keep levels for cointegration; all logs in 100*ln units)
yl_lvl = yl.copy()
yl_lvl[['co2', 'W875RX1', 'PCEPILFE']] = 100 * np.log(yl_lvl[['co2', 'W875RX1', 'PCEPILFE']])

for col in ['PCEPILFE', 'W875RX1', 'us_tavg_anomaly_long']:
    dy = yl_lvl[col].diff()
    m_means = dy.groupby(dy.index.month).mean()
    m_means = m_means - m_means.mean()  # exact zero-sum over 12 months -> zero drift
    s_step = dy.index.month.map(m_means).to_numpy(float, copy = True)
    s_step[0] = 0.0
    S = np.cumsum(s_step)
    yl_lvl[col] = yl_lvl[col] - (S - S.mean())

yl_d1 = yl_lvl.diff().dropna()
yl_d2 = yl_d1.diff().dropna()

# 2. Integration-order audit: Levels (c & ct), 1st Diff (c), 2nd Diff (c)
def integration_audit(lvl, d1, d2):
    rows = []
    for c in lvl.columns:
        x0, x1, x2 = lvl[c].to_numpy(float), d1[c].to_numpy(float), d2[c].to_numpy(float)
        adf0_c  = adfuller(x0, regression='c',  autolag='AIC')[1]
        adf0_ct = adfuller(x0, regression='ct', autolag='AIC')[1]
        kpss0_ct = kpss(x0, regression='ct', nlags='auto')[1]
        adf1_c  = adfuller(x1, regression='c',  autolag='AIC')[1]
        kpss1_c = kpss(x1, regression='c',  nlags='auto')[1]
        adf2_c  = adfuller(x2, regression='c',  autolag='AIC')[1]

        if adf0_ct < 0.05 and kpss0_ct > 0.05:
            tag = 'I(0) / trend-stat'
        elif adf1_c < 0.05 and kpss1_c > 0.05:
            tag = 'I(1)'
        elif adf1_c < 0.05 and kpss1_c <= 0.05:
            tag = 'I(1) w/ drift shift'
        else:
            tag = 'I(2) / watch'

        rows.append({
            'Variable': c,
            'ADF_lvl_c': round(adf0_c, 4), 'ADF_lvl_ct': round(adf0_ct, 4), 'KPSS_lvl_ct': round(kpss0_ct, 4),
            'ADF_d1_c': round(adf1_c, 4),  'KPSS_d1_c': round(kpss1_c, 4),
            'ADF_d2_c': round(adf2_c, 4),  'Class': tag
        })
    return pd.DataFrame(rows).set_index('Variable')

int_df = integration_audit(yl_lvl, yl_d1, yl_d2)
print("\n=== 1. Integration-Order Audit (p-values) ===\n", int_df.to_string())

# 3. Residual seasonality check on 1st differences (verifies CO2 deseasonalization & PCE January effect)
months = yl_d1.index.month
X_seas = sm.add_constant(pd.get_dummies(months, prefix='m', drop_first=True, dtype=float).set_axis(yl_d1.index))
R = np.eye(X_seas.shape[1])[1:]

seas_rows = []
for c in yl_d1.columns:
    ft = sm.OLS(yl_d1[c], X_seas).fit(cov_type='HAC', cov_kwds={'maxlags': 12}).f_test(R)
    fval, pval = np.asarray(ft.fvalue).item(), np.asarray(ft.pvalue).item()
    seas_rows.append({'Variable': c, 'F_stat': round(fval, 3), 'p_val': round(pval, 4), 'Seasonal': pval < 0.05})
seas_df = pd.DataFrame(seas_rows).set_index('Variable')
print("\n=== 2. Residual Seasonality Check (on 1st Diffs) ===\n", seas_df)

# 4. Fast robust outlier audit mask on 1st differences (MAD > 3.5; do NOT drop rows)
med = yl_d1.median()
mad = (yl_d1 - med).abs().median().clip(lower=1e-8)
outlier_mask_lr = ((yl_d1 - med).abs() / (1.4826 * mad)) > 3.5
print(f"\n=== 3. Outlier Months Flagged (>3.5 MAD in d1): {int(outlier_mask_lr.any(axis=1).sum())} / {len(yl_d1)} ===")
print(outlier_mask_lr.sum().rename('n_outliers'))

# 5. Save standardized levels/diffs & metadata for Steps 2–6
lvl_params = pd.DataFrame({'mean': yl_lvl.mean(), 'std': yl_lvl.std()})
d1_params  = pd.DataFrame({'mean': yl_d1.mean(),  'std': yl_d1.std()})

with open('idea2_step1.pkl', 'wb') as f:
    pickle.dump({
        'yl_lvl': yl_lvl,
        'yl_d1': yl_d1,
        'yl_lvl_std': (yl_lvl - lvl_params['mean']) / lvl_params['std'],
        'yl_d1_std': (yl_d1 - d1_params['mean']) / d1_params['std'],
        'lvl_params': lvl_params,
        'd1_params': d1_params,
        'int_df': int_df,
        'seas_df': seas_df,
        'outlier_mask_lr': outlier_mask_lr,
        'lr_cols': lr_cols,
    }, f)
print("\nSaved idea2_step1.pkl")







import pickle
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from causalts.cdnots import run_cdnots_plus
from causalts.ci_tests import RCOTGPU
from cdans import CDANs
from tigramite import data_processing as pp
from tigramite.jpcmciplus import JPCMCIplus
from tigramite.independence_tests.parcorr_mult import ParCorrMult

# 1. Load Step-1 outputs
with open('idea2_step1.pkl', 'rb') as f:
    v1 = pickle.load(f)

yl_lvl, yl_d1_std, cols = v1['yl_lvl'], v1['yl_d1_std'], v1['lr_cols']
X_d1 = yl_d1_std.to_numpy(float)
T, d = X_d1.shape
tau_max = 3

# 2. Causal-TS: CD-NOTS+ with nonlinear RCOTGPU (explicit time node C at index d)
ci_ts = RCOTGPU(data=X_d1, seed=42, device='cpu')
cts_res = run_cdnots_plus(
    df=yl_d1_std.reset_index(drop=True), indep_test=ci_ts,
    num_lags=tau_max, include_C=True, alpha=0.05, show_progress=True
)
cg_full = np.asarray(cts_res.cg_tig, dtype=int)         # (d + n_C, d + n_C, tau_max + 1)
cg_sys  = cg_full[:d, :d, :]                            # system-only graph
cts_chg = [cols[j] for j in range(d) if cg_full[d:, j, :].any()]
cts_edges = [(cols[i], cols[j], tau)
             for tau in range(tau_max + 1) for i in range(d) for j in range(d)
             if cg_sys[i, j, tau] != 0 and (tau > 0 or i != j)]

print("=== 1. Causal-TS CD-NOTS+ (RCOTGPU) ===")
print("Changing modules (C -> var):", cts_chg)
print(f"Edges ({len(cts_edges)}):", [f"{s}(t-{t})->{tgt}" for s, tgt, t in cts_edges])

# 3. CDANs (kci)
cd_res = CDANs(tau_max=tau_max, alpha=0.05, ci_test='kci', verbose = True).fit(X_d1)
cd_g = cd_res.graph
cd_chg = [cols[x] if isinstance(x, (int, np.integer)) else x for x in cd_g.changing_modules]
cd_lag = [(cols[int(s)], cols[int(t)], abs(int(l))) for s, t, l in sorted(cd_g.lagged_edges)]
cd_c = pd.DataFrame(cd_g.contemp_adj, index=cols, columns=cols)

print("\n=== 2. CDANs (kci) ===")
print("Changing modules:", cd_chg)

# 4. J-PCMCI+ across M=6 secular eras (~11 yrs each)
M = 6
Te = T // M
X_trim = X_d1[-M * Te:]
data_dict = {}
for m in range(M):
    dum = np.zeros((Te, M - 1))
    if m > 0:
        dum[:, m - 1] = 1.0
    data_dict[m] = np.hstack([X_trim[m * Te : (m + 1) * Te], dum])

vector_vars = {i: [(i, 0)] for i in range(d)}
vector_vars[d] = [(d + k, 0) for k in range(M - 1)]
var_names = cols + ['era_dummy']
node_class = {0: 'time_context', 1: 'time_context', **{i: 'system' for i in range(2, d)}, d: 'space_dummy'}

df_jp = pp.DataFrame(data=data_dict, vector_vars=vector_vars, analysis_mode='multiple', var_names=var_names)
jpc = JPCMCIplus(dataframe=df_jp, cond_ind_test=ParCorrMult(significance='analytic'),
                 node_classification=node_class, verbosity=1)
jp_graph = jpc.run_jpcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=0.05)['graph']
jp_chg = [cols[j] for j in range(d) if any(jp_graph[d, j, t] != '' for t in range(tau_max + 1))]

# 5. Cross-method edge consensus (CD-NOTS+ vs CDANs vs J-PCMCI+)
cd_lag_set = set(cd_lag)
rows = []
for tau in range(tau_max + 1):
    for i in range(d):
        for j in range(d):
            if tau == 0 and i == j:
                continue
            in_cts = int(cg_sys[i, j, tau] != 0)
            in_cd  = int(cd_c.iloc[i, j] != 0) if tau == 0 else int((cols[i], cols[j], tau) in cd_lag_set)
            jp_sym = jp_graph[i, j, tau]
            in_jp  = int(jp_sym != '' and jp_sym not in ('<--', '<-o', '<-x'))
            if in_cts or in_cd or in_jp:
                rows.append({
                    'Edge': f'{cols[i]}(t-{tau})->{cols[j]}', 'lag': tau,
                    'CDNOTS+': in_cts, 'CDANs': in_cd, 'JPCMCI+': jp_sym or '.',
                    'Votes': in_cts + in_cd + in_jp
                })
edge_cmp = pd.DataFrame(rows).sort_values(['lag', 'Votes'], ascending=[True, False])
print("\n=== 3. Edge Consensus (Votes >= 2) ===\n", edge_cmp[edge_cmp['Votes'] >= 2].to_string(index=False))

# 6. CD-NOD Phase III KNV driving force lambda(t)
def cdnod_knv(Y, X_pa=None, lam=1e-2):
    y = np.asarray(Y, float).reshape(-1, 1)
    N = len(y)
    c = np.linspace(0.0, 1.0, N).reshape(-1, 1)
    med_g = lambda Z: 1.0 / max(np.median(np.sum((Z[:, None] - Z[None, :]) ** 2, -1)[np.triu_indices(N, 1)]), 1e-8)
    Ky, Kc = rbf_kernel(y, gamma=med_g(y)), rbf_kernel(c, gamma=med_g(c))
    if X_pa is None:
        A = np.linalg.solve(Kc + lam * np.eye(N), Kc)
        Ml = A.T @ Ky @ A
    else:
        X = np.asarray(X_pa, float).reshape(N, -1)
        B = np.linalg.solve(rbf_kernel(X, gamma=med_g(X)) * Kc + lam * np.eye(N), Kc)
        Ml = (B.T @ Ky @ B) / (N ** 2)
    diag = np.diag(Ml)
    d2 = np.maximum(diag[:, None] + diag[None, :] - 2.0 * Ml, 0.0)
    MG = np.exp(-d2 / max(2.0 * np.median(d2[np.triu_indices(N, 1)]), 1e-12))
    H = np.eye(N) - np.ones((N, N)) / N
    vals, vecs = np.linalg.eigh(H @ MG @ H)
    idx_s = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[idx_s], 0.0), vecs[:, idx_s]
    pc1 = vecs[:, 0] * np.sqrt(vals[0])
    if np.corrcoef(pc1, c.ravel())[0, 1] < 0:
        pc1 = -pc1
    return (pc1 - pc1.mean()) / (pc1.std() + 1e-12), float(vals[0] / max(vals.sum(), 1e-12))

idx_knv = yl_d1_std.index[1:]
t_glob = yl_lvl.loc[idx_knv, 'global_land_ocean_anomaly'].to_numpy(float)
t_lin = np.linspace(0.0, 1.0, len(idx_knv))
knv_df = pd.DataFrame(index=idx_knv, columns=cols, dtype=float)
knv_rows = []

for j, name in enumerate(cols):
    X_pa = None if j < 2 else np.column_stack([X_d1[1:, :2], X_d1[:-1, j]])
    lam_t, ve = cdnod_knv(X_d1[1:, j], X_pa=X_pa)
    knv_df[name] = lam_t
    knv_rows.append({
        'Variable': name, 'Mode': 'Marginal' if j < 2 else 'Conditional',
        'CDNOTS+': name in cts_chg, 'CDANs': name in cd_chg, 'JPCMCI_Era': name in jp_chg,
        'VarExp_PC1': round(ve, 3),
        'Corr_Time': round(float(np.corrcoef(lam_t, t_lin)[0, 1]), 3),
        'Corr_GlobalT': round(float(np.corrcoef(lam_t, t_glob)[0, 1]), 3),
    })

knv_summary = pd.DataFrame(knv_rows).set_index('Variable')
print("\n=== 4. Nonstationary Modules & KNV Driving Force Summary ===\n", knv_summary.to_string())

with open('idea2_step2.pkl', 'wb') as f:
    pickle.dump({
        'cg_full': cg_full, 'cg_sys': cg_sys, 'cts_chg': cts_chg, 'cts_edges': cts_edges,
        'cd_chg': cd_chg, 'cd_lag': cd_lag, 'cd_c': cd_c,
        'jp_graph': jp_graph, 'jp_chg': jp_chg,
        'edge_cmp': edge_cmp, 'knv_df': knv_df, 'knv_summary': knv_summary,
    }, f)
print("\nSaved idea2_step2.pkl")








import pickle
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from statsmodels.tsa.vector_ar.vecm import coint_johansen

# 1. Load Step-1 levels
with open('idea2_step1.pkl', 'rb') as f:
    v1 = pickle.load(f)

yl_lvl, lr_cols = v1['yl_lvl'], v1['lr_cols']
i1_cols = ['co2', 'global_land_ocean_anomaly', 'W875RX1', 'PCEPILFE', 'ACMRNY10', 'ACMTP10']
thresh_col, b, tau = 'global_land_ocean_anomaly', 0.0, 0.15

def detrend_mat(Z, mode='demean'):
    n = Z.shape[0]
    if mode == 'demean':
        return Z - Z.mean(axis=0, keepdims=True)
    X = np.column_stack([np.ones(n), np.arange(1, n + 1, dtype=float)])
    return Z - X @ np.linalg.lstsq(X, Z, rcond=None)[0]

def breitung_eigs(Z, mode='demean'):
    Zb = detrend_mat(Z, mode=mode)
    Zb = Zb / (Zb.std(axis=0, keepdims=True) + 1e-12)  # exact scale-invariant conditioning
    Sb = np.cumsum(Zb, axis=0)
    vals = eigh(Zb.T @ Zb, Sb.T @ Sb + 1e-10 * np.eye(Z.shape[1]), eigvals_only=True)
    return np.sort(np.maximum(vals, 0.0))

def bartlett_lrv_regime(y, pos=True):
    dy = np.diff(y)
    ind = (y[1:] > 0.0) if pos else (y[1:] <= 0.0)
    m = max(int(ind.sum()), 1)
    L = int(np.floor(4.0 * (m / 100.0) ** (2.0 / 9.0)))
    lrv = np.sum((dy ** 2) * ind) / m
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        lrv += 2.0 * w * (np.sum(dy[l:] * dy[:-l] * ind[l:]) / m)
    return float(np.sqrt(max(lrv, 1e-10)))

def sim_crit(q_max, kind='SB', mode='demean', w0=0.0, tau=0.15, n_grid=400, n_sim=1000, seed=42):
    rng = np.random.default_rng(seed)
    crit = {}
    for q in range(1, q_max + 1):
        stats, tries = [], 0
        while len(stats) < n_sim and tries < n_sim * 25:
            tries += 1
            W = np.cumsum(rng.standard_normal((n_grid, q)), axis=0) / np.sqrt(n_grid)
            if kind == 'MB':
                w1 = w0 + W[:, 0]
                fp = float(np.mean(w1 > 0.0))
                if min(fp, 1.0 - fp) < tau:
                    continue
                Ws = (np.column_stack([np.maximum(w1, 0.0), np.minimum(w1, 0.0), W[:, 1:]])
                      if q > 1 else np.column_stack([np.maximum(w1, 0.0), np.minimum(w1, 0.0)]))
            else:
                Ws = W
            Wb = detrend_mat(Ws, mode=mode)
            Ub = np.cumsum(Wb, axis=0) / n_grid
            try:
                stats.append(float(np.trace(np.linalg.solve((Ub.T @ Ub) / n_grid, (Wb.T @ Wb) / n_grid))))
            except np.linalg.LinAlgError:
                continue
        arr = np.asarray(stats)
        crit[q] = tuple(float(np.quantile(arr, p)) for p in (0.90, 0.95, 0.99))
    return crit

def run_rank_suite(df_sub, cv_sb, cv_mb, mode='demean', k_ar=3):
    Z = df_sub.to_numpy(float)
    n, p = Z.shape
    y = df_sub[thresh_col].to_numpy(float) - b
    other = [c for c in df_sub.columns if c != thresh_col]
    Zs = np.column_stack([np.maximum(y, 0.0), np.minimum(y, 0.0), df_sub[other].to_numpy(float)])

    e_sb, e_mb = breitung_eigs(Z, mode=mode), breitung_eigs(Zs, mode=mode)
    joh = coint_johansen(Z, det_order=(0 if mode == 'demean' else 1), k_ar_diff=k_ar)

    rows = []
    for q0 in range(p, 0, -1):
        r0 = p - q0
        s_sb, s_mb = float((n ** 2) * e_sb[:q0].sum()), float((n ** 2) * e_mb[:q0 + 1].sum())
        j_tr, j_cv = float(joh.lr1[r0]), float(joh.cvt[r0, 1])
        rows.append({
            'H0_q': q0, 'H0_r': r0,
            'Joh_Tr': round(j_tr, 1), 'Joh_95': round(j_cv, 1), 'Joh_Rej': j_tr > j_cv,
            'SB_Stat': round(s_sb, 1), 'SB_95': round(cv_sb[q0][1], 1), 'SB_Rej': s_sb > cv_sb[q0][1],
            'MB_Stat': round(s_mb, 1), 'MB_95': round(cv_mb[q0][1], 1), 'MB_Rej': s_mb > cv_mb[q0][1],
        })
    tbl = pd.DataFrame(rows)
    infer_q = lambda col: int(tbl.loc[~tbl[col], 'H0_q'].iloc[0]) if (~tbl[col]).any() else 0
    return tbl, {'q_Joh': infer_q('Joh_Rej'), 'q_SB': infer_q('SB_Rej'), 'q_MB': infer_q('MB_Rej')}

# 2. Estimate nuisance parameter W_0 for global_land_ocean_anomaly & simulate CVs once
y_all = yl_lvl[thresh_col].to_numpy(float) - b
frac_pos = float(np.mean(y_all > 0.0))
w0_hat = float((y_all[0] / np.sqrt(len(y_all))) / bartlett_lrv_regime(y_all, pos=(y_all[0] > 0.0)))
w0_sim = float(np.clip(w0_hat, -1.5, 1.5))
print(f"Threshold '{thresh_col} > {b}': frac_pos = {frac_pos:.3f}, w0_hat = {w0_hat:.3f}")

results = {}
for mode in ('demean', 'linear'):
    cv_sb = sim_crit(len(lr_cols), kind='SB', mode=mode)
    cv_mb = sim_crit(len(lr_cols), kind='MB', mode=mode, w0=w0_sim, tau=tau)
    for tag, cols_sub in (('6_I1', i1_cols), ('8_Full', lr_cols)):
        tbl, meta = run_rank_suite(yl_lvl[cols_sub], cv_sb, cv_mb, mode=mode)
        results[f'{tag}_{mode}'] = {'table': tbl, 'meta': meta}
        print(f"\n=== {tag} ({mode}) | Inferred Common Trends q: {meta} ===")
        print(tbl.to_string(index=False))

with open('idea2_step3.pkl', 'wb') as f:
    pickle.dump({'results': results, 'frac_pos': frac_pos, 'w0_hat': w0_hat, 'i1_cols': i1_cols}, f)
print("\nSaved idea2_step3.pkl")


















import warnings, pickle
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh, eig
from sklearn.metrics.pairwise import rbf_kernel

with open('idea2_step1.pkl', 'rb') as f:
    yl_lvl = pickle.load(f)['yl_lvl']

# 1. Pure Macro-Bond slow state (zero climate vars -> non-circular) + Climate-Augmented twin
inc_yoy    = yl_lvl['W875RX1']  - yl_lvl['W875RX1'].shift(12)    # YoY % real income growth
pce_yoy    = yl_lvl['PCEPILFE'] - yl_lvl['PCEPILFE'].shift(12)   # YoY % core PCE inflation
real_rny10 = yl_lvl['ACMRNY10'] - pce_yoy                        # ex-post 10Y real expected rate (r* proxy)
S_macro = pd.DataFrame({
    'inc_yoy': inc_yoy, 'pce_yoy': pce_yoy,
    'real_rny10': real_rny10, 'ACMTP10': yl_lvl['ACMTP10'],
}, index=yl_lvl.index).dropna()

co2_yoy = (yl_lvl['co2'] - yl_lvl['co2'].shift(12)).loc[S_macro.index]
S_aug = pd.concat([
    S_macro, co2_yoy.rename('co2_yoy'),
    yl_lvl.loc[S_macro.index, ['global_land_ocean_anomaly', 'pdsi']]
], axis=1)

# 2. Composite RKHS Koopman RRR: Affine (1 + x^T y / d) + w_rbf * RBF (strictly nests VAR)
def comp_kernel(A, B, rbf_g, w_rbf=0.5):
    return (1.0 + (A @ B.T) / A.shape[1]) + w_rbf * rbf_kernel(A, B, gamma=rbf_g)

def fit_koopman_rrr(X, Y, gamma=1e-3, rank=6, ls_mult=1.0, w_rbf=0.5):
    n = len(X)
    d2 = np.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
    med_d2 = max(float(np.median(d2[np.triu_indices(n, 1)])), 1e-8)
    rbf_g = 1.0 / (2.0 * (ls_mult ** 2) * med_d2)
    K_X = comp_kernel(X, X, rbf_g, w_rbf) / n
    K_Y = comp_kernel(Y, Y, rbf_g, w_rbf) / n
    K_YX = comp_kernel(Y, X, rbf_g, w_rbf) / n
    ek, Qk = eigh(K_X)
    msk = ek > 1e-10
    d_pos, Q_pos = ek[msk], Qk[:, msk]
    Wh = (np.sqrt(d_pos / (d_pos + gamma))[:, None]) * Q_pos.T
    sig2, Qs = eigh(Wh @ K_Y @ Wh.T)
    top = np.argsort(sig2)[::-1][:min(rank, len(sig2))]
    U_r = Q_pos @ (Qs[:, top] / np.sqrt(d_pos * (d_pos + gamma))[:, None])
    return {'U_r': U_r, 'K_X': K_X, 'K_YX': K_YX, 'X': X, 'Y': Y, 'rbf_g': rbf_g, 'w_rbf': w_rbf, 'n': n}

def predict_koopman(mod, X_new):
    K_newX = comp_kernel(X_new, mod['X'], mod['rbf_g'], mod['w_rbf']) / mod['n']
    return K_newX @ mod['U_r'] @ (mod['U_r'].T @ mod['K_X'] @ mod['Y'])

# 3. 3-Month Out-of-Sample Horse Race (80/20 split, evaluated strictly on the 4 macro-bond targets)
step = 3
M_raw, A_raw = S_macro.to_numpy(float), S_aug.to_numpy(float)
sp = int((len(M_raw) - step) * 0.8)

def eval_block(Z_raw, target_cols=4):
    mu, sd = Z_raw[:sp + step].mean(0), Z_raw[:sp + step].std(0) + 1e-12
    Zs = (Z_raw - mu) / sd
    X_tr, Y_tr, X_va, Y_va = Zs[:sp], Zs[step:sp + step], Zs[sp:-step], Zs[sp + step:]
    B = np.linalg.lstsq(np.column_stack([np.ones(len(X_tr)), X_tr]), Y_tr[:, :target_cols], rcond=None)[0]
    var_mse = float(np.mean((Y_va[:, :target_cols] - np.column_stack([np.ones(len(X_va)), X_va]) @ B) ** 2))
    best = (np.inf, None)
    for rk in (4, 6, 8):
        for gm in (1e-4, 1e-3, 1e-2):
            for lm in (0.7, 1.0, 1.5):
                for wr in (0.25, 1.0):
                    m = fit_koopman_rrr(X_tr, Y_tr, gamma=gm, rank=rk, ls_mult=lm, w_rbf=wr)
                    mse = float(np.mean((Y_va[:, :target_cols] - predict_koopman(m, X_va)[:, :target_cols]) ** 2))
                    if mse < best[0]:
                        best = (mse, (rk, gm, lm, wr))
    return var_mse, best[0], best[1]

v_m, k_m, cfg_m = eval_block(M_raw, 4)
v_a, k_a, cfg_a = eval_block(A_raw, 4)
print("=== 1. Val 3-Month Macro-Bond MSE (80/20) ===")
print(f"Macro-Only  -> Linear VAR: {v_m:.4f} | Comp-RKHS Koopman {cfg_m}: {k_m:.4f}")
print(f"Climate-Aug -> Linear VAR: {v_a:.4f} | Comp-RKHS Koopman {cfg_a}: {k_a:.4f}")

# 4. Extract Macro-Only Slow Eigenfunctions (100% climate-free)
Ms = (M_raw - M_raw.mean(0)) / (M_raw.std(0) + 1e-12)
mod_m = fit_koopman_rrr(Ms[:-step], Ms[step:], gamma=cfg_m[1], rank=cfg_m[0], ls_mult=cfg_m[2], w_rbf=cfg_m[3])
R_r = mod_m['U_r'].T @ mod_m['K_X'] @ mod_m['K_YX'] @ mod_m['U_r']
lam, W = eig(R_r)
ord_i = np.argsort(-np.abs(lam))
lam, W = lam[ord_i], W[:, ord_i]
psi_all = np.sqrt(mod_m['n']) * (mod_m['K_X'] @ mod_m['U_r'] @ W)

psis, eig_rows = {}, []
for k in range(len(lam)):
    ml = float(np.abs(lam[k]))
    pre = np.real(psi_all[:, k])
    is_c = (pre.std() / (np.sqrt(np.mean(pre ** 2)) + 1e-12)) < 0.15
    is_d = (k > 0) and (abs(np.imag(lam[k])) > 1e-4) and (abs(lam[k] - np.conj(lam[k - 1])) < 1e-3)
    hl = (-step * np.log(2.0) / np.log(ml)) if (0.0 < ml < 0.9999) else np.inf
    eig_rows.append({'Mode': k, 'Re_lam': round(float(np.real(lam[k])), 4), 'Im_lam': round(float(np.imag(lam[k])), 4),
                     '|lam|_3m': round(ml, 4), 'HalfLife_mo': round(hl, 1) if np.isfinite(hl) else np.inf, 'Const': is_c})
    if (not is_c) and (not is_d) and len(psis) < 3:
        psis[f'psi_{len(psis) + 1}'] = (pre - pre.mean()) / (pre.std() + 1e-12)

eig_df = pd.DataFrame(eig_rows).set_index('Mode')
psi_df = pd.DataFrame(psis, index=S_macro.index[:-step])
load_df = pd.DataFrame({c: [round(float(np.corrcoef(psi_df[c], S_macro[s].iloc[:-step])[0, 1]), 3)
                            for s in S_macro.columns] for c in psi_df.columns}, index=S_macro.columns)
print("\n=== 2. Macro-Only Koopman Spectrum ===\n", eig_df)
print("\n=== 3. Slow Eigenfunction Loadings ===\n", load_df)

# 5. Warm-Side Threshold Scan CONTROLLING FOR LINEAR TIME t (Full & Pre-2020)
def warm_scan(y_ser, T_ser, t_min=-0.10, t_max=0.40):
    y = y_ser.to_numpy(float)
    y = (y - y.mean()) / (y.std() + 1e-12)
    Tg = T_ser.to_numpy(float)
    tt = np.linspace(0.0, 1.0, len(y))
    sst = float(np.sum(y ** 2))

    X0 = np.column_stack([np.ones_like(Tg), tt, Tg])
    b0 = np.linalg.lstsq(X0, y, rcond=None)[0]
    r2_0 = 1.0 - float(np.sum((y - X0 @ b0) ** 2)) / sst

    lo = max(t_min, float(np.quantile(Tg, 0.15)))
    hi = min(t_max, float(np.quantile(Tg, 0.88)))
    best = (-np.inf, lo, 8.0, 0.0, None)
    for ts in np.linspace(lo, hi, 26):
        for kap in (4.0, 8.0, 12.0):
            z = kap * (Tg - ts)
            spf = (np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))) / kap
            Xs = np.column_stack([np.ones_like(Tg), tt, Tg, spf])
            bs = np.linalg.lstsq(Xs, y, rcond=None)[0]
            r2 = 1.0 - float(np.sum((y - Xs @ bs) ** 2)) / sst
            if r2 > best[0]:
                best = (r2, float(ts), float(kap), float(bs[3]), bs)

    bs = best[4]
    z_b = best[2] * (Tg - best[1])
    spf_b = (np.maximum(z_b, 0.0) + np.log1p(np.exp(-np.abs(z_b)))) / best[2]
    y_adj = y - (bs[0] + bs[1] * tt)                       # exact time-adjusted points
    nl_c  = bs[2] * Tg + bs[3] * spf_b                     # exact softplus curve through y_adj
    X1    = np.column_stack([np.ones_like(Tg), Tg])
    lin_c = X1 @ np.linalg.lstsq(X1, y_adj, rcond=None)[0] # straight-line fit on same y_adj

    return {
        'R2_t+lin': round(r2_0, 3), 'R2_t+sp': round(best[0], 3),
        'dR2_warm': round(best[0] - r2_0, 3), 'T_star_C': round(best[1], 3),
        'kappa': best[2], 'gamma_sign': '+' if best[3] > 0 else '-'
    }, y_adj, lin_c, nl_c

Tg_ser = yl_lvl.loc[psi_df.index, 'global_land_ocean_anomaly']
pre_idx = psi_df.index[psi_df.index <= '2019-12-01']
targets = {**{c: psi_df[c] for c in list(psi_df.columns)[:2]},
           'inc_yoy': S_macro.loc[psi_df.index, 'inc_yoy'],
           'real_rny10': S_macro.loc[psi_df.index, 'real_rny10'],
           'ACMTP10': S_macro.loc[psi_df.index, 'ACMTP10']}

scan_rows, curves = [], {}
for name, ser in targets.items():
    r_f, ya, lc, nc = warm_scan(ser, Tg_ser)
    r_p, *_ = warm_scan(ser.loc[pre_idx], Tg_ser.loc[pre_idx])
    scan_rows.append({'Target': name, **r_f, 'dR2_pre20': r_p['dR2_warm'], 'T*_pre20': r_p['T_star_C']})
    curves[name] = (ya, lc, nc)

scan_df = pd.DataFrame(scan_rows).set_index('Target')
print("\n=== 4. Warm-Side Threshold Scan (Controlling for Linear Time t) ===\n", scan_df)

# Plot time-adjusted curves vs. global warming
Tg_arr = Tg_ser.to_numpy(float)
ord_t = np.argsort(Tg_arr)
fig, axes = plt.subplots(1, len(curves), figsize=(3.4 * len(curves), 3.1), sharex=True)
for ax, (name, (ya, lc, nc)) in zip(axes, curves.items()):
    ax.scatter(Tg_arr, ya, s=8, alpha=0.25, color='#607D8B')
    ax.plot(Tg_arr[ord_t], lc[ord_t], color='#D93025', ls='--', lw=1.3, label='Linear')
    ax.plot(Tg_arr[ord_t], nc[ord_t], color='#1A73E8', lw=2.0, label='Softplus')
    ax.axvline(scan_df.loc[name, 'T_star_C'], color='#00897B', ls=':', lw=1.2)
    ax.set_title(f"{name}\ndR2={scan_df.loc[name, 'dR2_warm']:.3f} (pre20={scan_df.loc[name, 'dR2_pre20']:.3f}), T*={scan_df.loc[name, 'T_star_C']:.2f}C", fontsize=8.5)
    ax.set_xlabel('Global Temp Anomaly (C)', fontsize=8.5)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig('fig_idea2_koopman_v2.png', dpi=250, bbox_inches='tight')
plt.show()

with open('idea2_step4_v2.pkl', 'wb') as f:
    pickle.dump({
        'S_macro': S_macro, 'S_aug': S_aug, 'eig_df': eig_df, 'psi_df': psi_df,
        'load_df': load_df, 'scan_df': scan_df, 'mse': {'var_m': v_m, 'koop_m': k_m, 'var_a': v_a, 'koop_a': k_a},
    }, f)
print("\nSaved idea2_step4_v2.pkl & fig_idea2_koopman_v2.png")

















import copy, math, zlib, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import chi2
from statsmodels.tsa.stattools import adfuller, kpss

# 1. Load Step-1 levels (no KNV macro control needed once non-stationary th2 is dropped)
with open('idea2_step1.pkl', 'rb') as f:
    v1 = pickle.load(f)

yl_lvl, cols = v1['yl_lvl'], v1['lr_cols']
d, r, P_lag = len(cols), 3, 2  # r=3 stationary physical equilibria -> q=5 permanent trends
N = len(yl_lvl)

Z_np = yl_lvl.to_numpy(float)
dZ_np = np.vstack([np.zeros((1, d)), np.diff(Z_np, axis=0)])
pos = np.arange(P_lag + 1, N)
idx_eff = yl_lvl.index[pos]
T_eff = len(pos)

# Structural CRSC & Physical Block-Exogeneity Masks
order = [0, 1, 3, 2, 4, 5, 7, 6]
pos_ord = {node: k for k, node in enumerate(order)}
M_B0 = np.zeros((d, d), dtype=float)
for i in range(d):
    for j in range(d):
        if i != j and pos_ord[i] < pos_ord[j]:
            M_B0[j, i] = 1.0

M_alpha = np.zeros((d, r), dtype=float)
M_alpha[1, 0] = 1.0     # global_T -> energy balance only (co2 stays pure permanent trend)
M_alpha[2:4, :] = 1.0   # local climate -> EB + local heat/drought equilibria
M_alpha[4:, :] = 1.0    # macro-bond -> all 3 stationary physical equilibria

M_gam = np.ones((d, P_lag * d), dtype=float)
for l in range(P_lag):
    M_gam[:2, l * d + 2 : (l + 1) * d] = 0.0
    M_gam[2:4, l * d + 4 : (l + 1) * d] = 0.0

M_eta = np.ones((d, 3), dtype=float)
M_eta[0, :] = 0.0  # co2 homoskedastic

def build_dataset(tr_idx):
    dz_sd = dZ_np[pos[tr_idx]].std(axis=0) + 1e-8
    Y = dZ_np[pos] / dz_sd
    Ylag = np.hstack([dZ_np[pos - l] / dz_sd for l in range(1, P_lag + 1)])
    Z_lag1 = Z_np[pos - 1]
    z_mu, z_sd = Z_lag1[tr_idx].mean(axis=0), Z_lag1[tr_idx].std(axis=0) + 1e-8
    Zs = (Z_lag1 - z_mu) / z_sd
    Tg = Z_lag1[:, 1]

    # Exact OLS initialization on tr_idx
    b1 = np.linalg.lstsq(np.column_stack([np.ones(len(tr_idx)), Zs[tr_idx, 0]]), Zs[tr_idx, 1], rcond=None)[0]
    b2 = np.linalg.lstsq(np.column_stack([np.ones(len(tr_idx)), Zs[tr_idx, 1]]), Zs[tr_idx, 2], rcond=None)[0]
    b3 = np.linalg.lstsq(np.column_stack([np.ones(len(tr_idx)), Zs[tr_idx, 1]]), Zs[tr_idx, 3], rcond=None)[0]
    th_tr = np.column_stack([
        Zs[tr_idx, 1] - (b1[0] + b1[1] * Zs[tr_idx, 0]),
        Zs[tr_idx, 2] - (b2[0] + b2[1] * Zs[tr_idx, 1]),
        Zs[tr_idx, 3] - (b3[0] + b3[1] * Zs[tr_idx, 1]),
    ])
    c0, B0, a0, G0, s0 = np.zeros(d), np.zeros((d, d)), np.zeros((d, r)), np.zeros((d, P_lag * d)), np.zeros(d)
    for j in range(d):
        bi, ai, gi = np.where(M_B0[j] > 0)[0], np.where(M_alpha[j] > 0)[0], np.where(M_gam[j] > 0)[0]
        Xj = np.column_stack([np.ones(len(tr_idx)), Y[tr_idx][:, bi], th_tr[:, ai], Ylag[tr_idx][:, gi]])
        coef = np.linalg.lstsq(Xj, Y[tr_idx, j], rcond=None)[0]
        k = 1
        c0[j] = coef[0]
        B0[j, bi] = coef[k : k + len(bi)]; k += len(bi)
        a0[j, ai] = coef[k : k + len(ai)]; k += len(ai)
        G0[j, gi] = coef[k : k + len(gi)]
        s0[j] = np.log(max((Y[tr_idx, j] - Xj @ coef).std(), 1e-3))

    tens = [torch.tensor(a, dtype=torch.float32) for a in (Y, Ylag, Zs, Tg)]
    init_d = dict(b1=b1, b2=b2, b3=b3, c=c0, B0=B0, alpha=a0, Gamma=G0, const_s=s0)
    return tens, init_d, dz_sd, z_mu, z_sd

# 2. Strictly Nested CRSC Nonlinear VECM (M1 subset M2 subset M3)
class CRSCVecmV2(nn.Module):
    def __init__(self, init_d, use_softplus=False, use_exp_vol=False, T_star_init=0.20):
        super().__init__()
        self.use_softplus, self.use_exp_vol = use_softplus, use_exp_vol
        for nm, arr in (('M_B0', M_B0), ('M_alpha', M_alpha), ('M_gam', M_gam), ('M_eta', M_eta)):
            self.register_buffer(nm, torch.tensor(arr, dtype=torch.float32))

        for nm in ('b1', 'b2', 'b3', 'c', 'B0', 'alpha', 'Gamma', 'const_s'):
            setattr(self, nm, nn.Parameter(torch.tensor(init_d[nm], dtype=torch.float32)))
        self.raw_df = nn.Parameter(torch.full((d,), 5.5))

        if use_softplus:
            p0 = float(np.clip((T_star_init + 0.05) / 0.45, 0.05, 0.95))
            self.raw_Tstar = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0))))
            self.raw_kappa = nn.Parameter(torch.tensor(-0.34))  # init kappa ~ 8
            self.gamma = nn.Parameter(torch.zeros(r))           # softplus curvature on [EB, usT, pdsi]
            self.phi_warm = nn.Parameter(torch.zeros(4, 2))     # warm-gated [usT, pdsi] -> 4 macro (exact CRSC)
        else:
            self.raw_Tstar = self.raw_kappa = self.gamma = self.phi_warm = None

        self.eta = nn.Parameter(torch.zeros(d, 3)) if use_exp_vol else None

    def df(self): return 2.5 + F.softplus(self.raw_df)
    def T_star(self): return (-0.05 + 0.45 * torch.sigmoid(self.raw_Tstar)) if self.use_softplus else torch.tensor(0.20)
    def kappa(self): return (3.0 + 12.0 * torch.sigmoid(self.raw_kappa)) if self.use_softplus else torch.tensor(8.0)

    def equilibria(self, Zs, Tg):
        sp_w = F.softplus(self.kappa() * (Tg - self.T_star())) / self.kappa() if self.use_softplus else torch.zeros_like(Tg)
        g1, g2, g3 = (self.gamma[0], self.gamma[1], self.gamma[2]) if self.use_softplus else (0.0, 0.0, 0.0)
        th1 = Zs[:, 1] - (self.b1[0] + self.b1[1] * Zs[:, 0]) + g1 * sp_w
        th2 = Zs[:, 2] - (self.b2[0] + self.b2[1] * Zs[:, 1]) + g2 * sp_w
        th3 = Zs[:, 3] - (self.b3[0] + self.b3[1] * Zs[:, 1]) + g3 * sp_w
        return torch.stack([th1, th2, th3], dim=1), sp_w

    def inverse(self, Y, Ylag, Zs, Tg):
        th, sp_w = self.equilibria(Zs, Tg)
        mu = (self.c.unsqueeze(0) + Y @ (self.B0 * self.M_B0).T
              + th @ (self.alpha * self.M_alpha).T + Ylag @ (self.Gamma * self.M_gam).T)
        if self.use_softplus:
            # Strictly upstream local climate changes (cols 2, 3) into macro (cols 4..7) -> preserves triangularity
            add_m = sp_w.unsqueeze(1) * (Y[:, [2, 3]] @ self.phi_warm.T)
            mu = torch.cat([mu[:, :4], mu[:, 4:] + add_m], dim=1)
        if self.use_exp_vol:
            phys_stress = torch.sqrt(th[:, 1] ** 2 + th[:, 2] ** 2 + 0.05) - 1.2
            vol_x = torch.stack([Zs[:, 1], sp_w / 0.20, phys_stress], dim=1)
            ds = vol_x @ (self.eta * self.M_eta).T
            s = (self.const_s.unsqueeze(0) + 1.5 * torch.tanh(ds / 1.5)).clamp(-3.0, 2.0)
        else:
            s = self.const_s.unsqueeze(0).expand(Y.size(0), -1)
        return (Y - mu) * torch.exp(-s), s, th

    def nll(self, Y, Ylag, Zs, Tg, macro_only=False):
        eps, log_s, _ = self.inverse(Y, Ylag, Zs, Tg)
        nu = self.df().unsqueeze(0)
        nll_j = (torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0)) + 0.5 * torch.log(nu * np.pi)
                 + 0.5 * (nu + 1.0) * torch.log1p((eps ** 2) / nu) + log_s)
        return nll_j[:, 4:].sum(1).mean() if macro_only else nll_j.sum(1).mean()

def train_mle(tens, tr_idx, init_d, init_from=None, wd=0.0, stages=((500, 4e-3), (500, 1e-3)),
              seed=42, **kwargs):
    torch.manual_seed(seed)
    tr = [x[tr_idx] for x in tens]
    net = CRSCVecmV2(init_d, **kwargs)
    if init_from is not None:
        sd = net.state_dict()
        for k, val in init_from.state_dict().items():
            if k in sd and sd[k].shape == val.shape:
                sd[k] = val.clone()
        net.load_state_dict(sd)

    decay = [p for nm, p in net.named_parameters() if nm in ('gamma', 'phi_warm', 'eta')]
    no_decay = [p for nm, p in net.named_parameters() if nm not in ('gamma', 'phi_warm', 'eta')]
    best_loss, best_state = np.inf, copy.deepcopy(net.state_dict())
    for n_ep, lr in stages:
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': wd},
                                 {'params': no_decay, 'weight_decay': 0.0}], lr=lr)
        for _ in range(n_ep):
            net.train(); opt.zero_grad()
            loss = net.nll(*tr)
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
            lv = float(loss.item())
            if lv < best_loss:
                best_loss, best_state = lv, copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state); net.eval()
    return net, best_loss

def fit_nested_trio(tens, tr_idx, init_d, wd=0.0, fast=False):
    st1 = ((400, 4e-3), (350, 1e-3)) if fast else ((700, 5e-3), (700, 1e-3))
    st2 = ((350, 3e-3), (300, 8e-4)) if fast else ((600, 3e-3), (600, 8e-4))
    m1, _ = train_mle(tens, tr_idx, init_d, wd=wd, stages=st1, use_softplus=False, use_exp_vol=False)

    # Profile scan over T_star_init so M2 never gets stuck in a local plateau
    grid_T = (0.05, 0.20, 0.30) if fast else (0.00, 0.10, 0.18, 0.25, 0.32)
    best_m2, best_l2 = None, np.inf
    for t0 in grid_T:
        cand, lc = train_mle(tens, tr_idx, init_d, init_from=m1, wd=wd,
                             stages=((250, 3e-3),), use_softplus=True, use_exp_vol=False, T_star_init=t0)
        if lc < best_l2:
            best_l2, best_m2 = lc, cand
    m2, _ = train_mle(tens, tr_idx, init_d, init_from=best_m2, wd=wd,
                      stages=st2, use_softplus=True, use_exp_vol=False)
    m3, _ = train_mle(tens, tr_idx, init_d, init_from=m2, wd=wd,
                      stages=st2, use_softplus=True, use_exp_vol=True)
    return {'M1_LinVECM': m1, 'M2_DGP2A_Softplus': m2, 'M3_DGP2B_ExpVol': m3}

# 3. Full-Sample Unpenalized MLE (Exact Nested LR Tests & BIC)
all_idx = np.arange(T_eff)
tens_full, init_full, dz_sd, z_mu, z_sd = build_dataset(all_idx)
models = fit_nested_trio(tens_full, all_idx, init_full, wd=0.0, fast=False)

k_m1 = 6 + d + int(M_B0.sum()) + int(M_alpha.sum()) + int(M_gam.sum()) + 2 * d
k_map = {'M1_LinVECM': k_m1, 'M2_DGP2A_Softplus': k_m1 + 13, 'M3_DGP2B_ExpVol': k_m1 + 34}
jac_tot, jac_mac = float(np.sum(np.log(dz_sd))), float(np.sum(np.log(dz_sd[4:])))

# 4. 5-Fold Embargoed Alternating Block-CV (15 blocks mod 5, 3-month embargo -> warm obs in EVERY train fold)
blk_id = np.floor(np.linspace(0, 15 - 1e-9, T_eff)).astype(int)
cv_tot = {nm: [] for nm in k_map}
cv_mac = {nm: [] for nm in k_map}
for f in range(5):
    va_m = (blk_id % 5) == f
    emb = va_m.copy()
    for sh in range(1, P_lag + 2):
        emb[sh:] |= va_m[:-sh]
        emb[:-sh] |= va_m[sh:]
    tr_i, va_i = np.where(~emb)[0], np.where(va_m)[0]
    t_f, init_f, sd_f, _, _ = build_dataset(tr_i)
    jt_f, jm_f = float(np.sum(np.log(sd_f))), float(np.sum(np.log(sd_f[4:])))
    va_t = [x[va_i] for x in t_f]
    m_fold = fit_nested_trio(t_f, tr_i, init_f, wd=2e-2, fast=True)
    with torch.no_grad():
        for nm, mod in m_fold.items():
            cv_tot[nm].append(mod.nll(*va_t, macro_only=False).item() + jt_f)
            cv_mac[nm].append(mod.nll(*va_t, macro_only=True).item() + jm_f)

# Compile Model Comparison, LR Tests & BIC (all NLLs in natural-unit density scale)
rows, lls = [], {}
with torch.no_grad():
    for nm, mod in models.items():
        nll_t = mod.nll(*tens_full, macro_only=False).item() + jac_tot
        nll_m = mod.nll(*tens_full, macro_only=True).item() + jac_mac
        ll = -T_eff * nll_t
        lls[nm] = ll
        rows.append({
            'Model': nm, 'Params': k_map[nm], 'LogLik': round(ll, 1),
            'BIC': round(-2.0 * ll + k_map[nm] * math.log(T_eff), 1),
            'CV_Total_NLL': round(float(np.mean(cv_tot[nm])), 4),
            'CV_Macro_NLL': round(float(np.mean(cv_mac[nm])), 4),
        })
cmp_df = pd.DataFrame(rows).set_index('Model')
print("=== 1. Nested CRSC VECM Comparison (r=3, Exact MLE + 5-Fold Embargoed Block-CV) ===\n", cmp_df)

for a, b in (('M1_LinVECM', 'M2_DGP2A_Softplus'), ('M2_DGP2A_Softplus', 'M3_DGP2B_ExpVol'), ('M1_LinVECM', 'M3_DGP2B_ExpVol')):
    lr_stat = max(2.0 * (lls[b] - lls[a]), 0.0)
    df_lr = k_map[b] - k_map[a]
    print(f"  LR Test {b} vs {a}: stat = {lr_stat:.2f} (df={df_lr}), p = {chi2.sf(lr_stat, df_lr):.4g}")

# 5. Inspect Nonlinear Curvatures, Speed of Adjustment, Warm Propagation & Volatility Loadings
m2, m3 = models['M2_DGP2A_Softplus'], models['M3_DGP2B_ExpVol']
T_star_hat = float(m3.T_star().item())
print(f"\n=== 2. Nonlinear Parameters & Volatility Amplification (M3_DGP2B) ===")
print(f"T_star = {T_star_hat:.3f} C (warm_n = {int((Z_np[pos - 1, 1] > T_star_hat).sum())}/{T_eff}) | kappa = {m3.kappa().item():.2f}")
print("Softplus curvatures gamma [th1_EB, th2_usT, th3_pdsi]:", np.round(m3.gamma.detach().numpy(), 4))
print("Student-t dfs (macro):", pd.Series(m3.df().detach().numpy()[4:], index=cols[4:]).round(2).to_dict())

alpha_df = pd.DataFrame((m3.alpha * m3.M_alpha).detach().numpy(), index=cols,
                        columns=['th1_EB', 'th2_usT', 'th3_pdsi']).round(4)
phi_df = pd.DataFrame(m3.phi_warm.detach().numpy(), index=cols[4:],
                      columns=['sp*d_usT', 'sp*d_pdsi']).round(4)
print("\nSpeed of Adjustment alpha (std dZ units):\n", alpha_df)
print("\nWarm-Gated Short-Run Local-Climate -> Macro Slopes (phi_warm):\n", phi_df)

with torch.no_grad():
    eps_all, log_s_all, th_all = m3.inverse(*tens_full)
    scale_df = pd.DataFrame(torch.exp(log_s_all).numpy(), index=idx_eff, columns=cols)
    eta_df = pd.DataFrame((m3.eta * m3.M_eta).detach().numpy(), index=cols,
                          columns=['eta_Tglob', 'eta_WarmConvex', 'eta_PhysStress']).round(4)
    Tg_eff = Z_np[pos - 1, 1]
    eta_df['Warm_vs_Cool_%'] = ((scale_df.loc[Tg_eff > T_star_hat].mean()
                                 / scale_df.loc[Tg_eff <= T_star_hat].mean() - 1.0) * 100.0).round(1)
print("\nDGP 2B Multiplicative Volatility Loadings & Warm-vs-Cool Scale Shift:\n", eta_df)

# 6. Hamzi et al. (2026) Stationarity-First & Complexity Audit
def lz(s):
    b = np.asarray(s, np.float32).tobytes()
    return len(zlib.compress(b)) / len(b)
def spec_ent(s):
    P = np.abs(np.fft.rfft(np.asarray(s, float) - np.mean(s)))[1:] ** 2
    p = P[P > 0] / P.sum()
    return float(-np.sum(p * np.log(p)) / np.log(len(P)))
def perm_ent(s, m=3):
    pats = np.argsort(np.lib.stride_tricks.sliding_window_view(np.asarray(s, float), m), axis=1)
    _, cnt = np.unique(pats, axis=0, return_counts=True)
    p = cnt / cnt.sum()
    return float(-np.sum(p * np.log(p)) / math.log(math.factorial(m)))
def dim_h(s):
    x = np.asarray(s, float)
    h = np.clip(0.5 * np.log2((np.mean((x[2:] - x[:-2]) ** 2) + 1e-12) / (np.mean(np.diff(x) ** 2) + 1e-12)), 0.01, 0.99)
    return float(2.0 - h)

def audit_block(df):
    return pd.DataFrame({
        'ADF_p':   df.apply(lambda s: adfuller(s, regression='c', autolag='AIC')[1]),
        'KPSS_p':  df.apply(lambda s: kpss(s, regression='c', nlags='auto')[1]),
        'LZ_f32':  df.apply(lz),
        'SpecEnt': df.apply(spec_ent),
        'PermEnt': df.apply(perm_ent),
        'Dim_H':   df.apply(dim_h),
    }).round(4)

th_df = pd.DataFrame(th_all.numpy(), index=idx_eff, columns=['th1_EB', 'th2_usT', 'th3_pdsi'])
eps_df = pd.DataFrame(eps_all.numpy(), index=idx_eff, columns=cols)
print("\n=== 3A. Equilibrium Errors (r=3) Stationarity & Complexity Audit ===\n", audit_block(th_df))
print("\n=== 3B. Structural Innovations (eps_t) Stationarity & Complexity Audit ===\n", audit_block(eps_df))

# 7. Save for Step 6 (Permanent vs. Transitory Nonlinear IRFs)
torch.save({
    'states': {k: m.state_dict() for k, m in models.items()},
    'init_dict': init_full, 'order': order, 'cols': cols, 'P_lag': P_lag, 'r': r,
    'M_B0': M_B0, 'M_alpha': M_alpha, 'M_gam': M_gam, 'M_eta': M_eta,
    'dz_sd': dz_sd, 'z_mu': z_mu, 'z_sd': z_sd, 'T_star_hat': T_star_hat,
    'cmp_df': cmp_df, 'alpha_df': alpha_df, 'phi_df': phi_df, 'eta_df': eta_df,
}, 'idea2_step5_v2.pt')
print("\nSaved idea2_step5_v2.pt")




















import copy, math, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from statsmodels.tsa.stattools import adfuller, kpss

# 1. Load Step-1 levels & Step-5 fitted models
with open('idea2_step1.pkl', 'rb') as f:
    yl_lvl = pickle.load(f)['yl_lvl']
ckpt = torch.load('idea2_step5_v2.pt', weights_only=False)

cols, order, P_lag, r = ckpt['cols'], ckpt['order'], ckpt['P_lag'], ckpt['r']
M_B0, M_alpha, M_gam, M_eta = ckpt['M_B0'], ckpt['M_alpha'], ckpt['M_gam'], ckpt['M_eta']
dz_sd, z_mu, z_sd, init_d = ckpt['dz_sd'], ckpt['z_mu'], ckpt['z_sd'], ckpt['init_dict']
d, macro_cols = len(cols), cols[4:]

Z_np = yl_lvl[cols].to_numpy(float)
dZ_np = np.vstack([np.zeros((1, d)), np.diff(Z_np, axis=0)])
pos = np.arange(P_lag + 1, len(Z_np))
T_eff = len(pos)

Y_np = dZ_np[pos] / dz_sd
Ylag_np = np.hstack([dZ_np[pos - l] / dz_sd for l in range(1, P_lag + 1)])
Z_lag1 = Z_np[pos - 1]
Zs_np = (Z_lag1 - z_mu) / z_sd
Tg_np = Z_lag1[:, 1]
tens = [torch.tensor(a, dtype=torch.float32) for a in (Y_np, Ylag_np, Zs_np, Tg_np)]

class CRSCVecmV2(nn.Module):
    def __init__(self, init_dict, use_softplus=False, use_exp_vol=False, T_star_init=0.20):
        super().__init__()
        self.use_softplus, self.use_exp_vol = use_softplus, use_exp_vol
        for nm, arr in (('M_B0', M_B0), ('M_alpha', M_alpha), ('M_gam', M_gam), ('M_eta', M_eta)):
            self.register_buffer(nm, torch.tensor(arr, dtype=torch.float32))
        for nm in ('b1', 'b2', 'b3', 'c', 'B0', 'alpha', 'Gamma', 'const_s'):
            setattr(self, nm, nn.Parameter(torch.tensor(init_dict[nm], dtype=torch.float32)))
        self.raw_df = nn.Parameter(torch.full((d,), 5.5))
        if use_softplus:
            p0 = float(np.clip((T_star_init + 0.05) / 0.45, 0.05, 0.95))
            self.raw_Tstar = nn.Parameter(torch.tensor(math.log(p0 / (1.0 - p0))))
            self.raw_kappa = nn.Parameter(torch.tensor(-0.34))
            self.gamma = nn.Parameter(torch.zeros(r))
            self.phi_warm = nn.Parameter(torch.zeros(4, 2))
        else:
            self.raw_Tstar = self.raw_kappa = self.gamma = self.phi_warm = None
        self.eta = nn.Parameter(torch.zeros(d, 3)) if use_exp_vol else None

    def df(self): return 2.5 + F.softplus(self.raw_df)
    def T_star(self): return (-0.05 + 0.45 * torch.sigmoid(self.raw_Tstar)) if self.use_softplus else torch.tensor(0.20)
    def kappa(self): return (3.0 + 12.0 * torch.sigmoid(self.raw_kappa)) if self.use_softplus else torch.tensor(8.0)

    def equilibria(self, Zs, Tg):
        sp_w = F.softplus(self.kappa() * (Tg - self.T_star())) / self.kappa() if self.use_softplus else torch.zeros_like(Tg)
        g1, g2, g3 = (self.gamma[0], self.gamma[1], self.gamma[2]) if self.use_softplus else (0.0, 0.0, 0.0)
        th1 = Zs[:, 1] - (self.b1[0] + self.b1[1] * Zs[:, 0]) + g1 * sp_w
        th2 = Zs[:, 2] - (self.b2[0] + self.b2[1] * Zs[:, 1]) + g2 * sp_w
        th3 = Zs[:, 3] - (self.b3[0] + self.b3[1] * Zs[:, 1]) + g3 * sp_w
        return torch.stack([th1, th2, th3], dim=1), sp_w

    def inverse(self, Y, Ylag, Zs, Tg):
        th, sp_w = self.equilibria(Zs, Tg)
        mu = (self.c.unsqueeze(0) + Y @ (self.B0 * self.M_B0).T
              + th @ (self.alpha * self.M_alpha).T + Ylag @ (self.Gamma * self.M_gam).T)
        if self.use_softplus:
            add_m = sp_w.unsqueeze(1) * (Y[:, [2, 3]] @ self.phi_warm.T)
            mu = torch.cat([mu[:, :4], mu[:, 4:] + add_m], dim=1)
        s = self.const_s.unsqueeze(0).expand(Y.size(0), -1)
        return (Y - mu) * torch.exp(-s), s, th

    def nll(self, Y, Ylag, Zs, Tg):
        eps, log_s, _ = self.inverse(Y, Ylag, Zs, Tg)
        nu = self.df().unsqueeze(0)
        return (torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0)) + 0.5 * torch.log(nu * np.pi)
                + 0.5 * (nu + 1.0) * torch.log1p((eps ** 2) / nu) + log_s).sum(1).mean()

m1 = CRSCVecmV2(init_d, use_softplus=False); m1.load_state_dict(ckpt['states']['M1_LinVECM']); m1.eval()
m2 = CRSCVecmV2(init_d, use_softplus=True);  m2.load_state_dict(ckpt['states']['M2_DGP2A_Softplus']); m2.eval()

# 2. Audit M2's own equilibria & auto-stabilize gamma only if any equilibrium fails ADF_p < 0.05
def audit_m2(mod):
    with torch.no_grad():
        eps, _, th = mod.inverse(*tens)
    th_np = th.numpy()
    rows = []
    for k, nm in enumerate(('th1_EB', 'th2_usT', 'th3_pdsi')):
        s = th_np[:, k]
        P = np.abs(np.fft.rfft(s - s.mean()))[1:] ** 2
        p = P[P > 0] / P.sum()
        rows.append({
            'Eq': nm, 'ADF_p': round(adfuller(s, regression='c', autolag='AIC')[1], 4),
            'KPSS_p': round(kpss(s, regression='c', nlags='auto')[1], 4),
            'SpecEnt': round(float(-np.sum(p * np.log(p)) / np.log(len(P))), 4),
        })
    return pd.DataFrame(rows).set_index('Eq'), eps.numpy()

m2_eq, eps_m2 = audit_m2(m2)
print("=== 1. M2_DGP2A_Softplus Equilibrium Audit ===")
print(f"T_star = {m2.T_star().item():.3f} C | kappa = {m2.kappa().item():.2f} | gamma = {np.round(m2.gamma.detach().numpy(), 3)}")
print(m2_eq)

gamma_pen = 0.0
if (m2_eq['ADF_p'] >= 0.05).any():
    print("-> Non-stationary equilibrium detected in M2; running mild gamma regularization (pen=0.05)...")
    gamma_pen = 0.05
    m2_stab = CRSCVecmV2(init_d, use_softplus=True, T_star_init=float(m2.T_star().item()))
    sd = m2_stab.state_dict()
    for k, val in m1.state_dict().items():
        if k in sd and sd[k].shape == val.shape: sd[k] = val.clone()
    m2_stab.load_state_dict(sd)
    opt = torch.optim.AdamW(m2_stab.parameters(), lr=2e-3, weight_decay=0.0)
    for _ in range(500):
        m2_stab.train(); opt.zero_grad()
        loss = m2_stab.nll(*tens) + gamma_pen * (m2_stab.gamma ** 2).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(m2_stab.parameters(), 5.0); opt.step()
    m2 = m2_stab.eval()
    m2_eq, eps_m2 = audit_m2(m2)
    print(f"Stabilized M2: T_star = {m2.T_star().item():.3f} C | gamma = {np.round(m2.gamma.detach().numpy(), 3)}")
    print(m2_eq)

with torch.no_grad():
    eps_m1 = m1.inverse(*tens)[0].numpy()

# 3. Fast Vectorized NumPy 10-Year Forward Recursion (Natural Units)
def extract_np(mod):
    with torch.no_grad():
        return dict(
            use_sp=mod.use_softplus,
            b1=mod.b1.numpy(), b2=mod.b2.numpy(), b3=mod.b3.numpy(), c=mod.c.numpy(),
            B0=(mod.B0 * mod.M_B0).numpy(), alpha=(mod.alpha * mod.M_alpha).numpy(),
            Gamma=(mod.Gamma * mod.M_gam).numpy(), exp_s=np.exp(mod.const_s.numpy()),
            T_star=float(mod.T_star().item()), kappa=float(mod.kappa().item()),
            gamma=mod.gamma.numpy() if mod.use_softplus else np.zeros(r),
            phi=mod.phi_warm.numpy() if mod.use_softplus else np.zeros((4, 2)),
        )

def step_np(p, Z_prev, Ylag, eps, shock_idx=None, delta_nat=0.0):
    Zs = (Z_prev - z_mu) / z_sd
    Tg = Z_prev[:, 1]
    if p['use_sp']:
        x = p['kappa'] * (Tg - p['T_star'])
        sp_w = (np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))) / p['kappa']
        g1, g2, g3 = p['gamma']
    else:
        sp_w, g1, g2, g3 = np.zeros(len(Tg)), 0.0, 0.0, 0.0

    th = np.column_stack([
        Zs[:, 1] - (p['b1'][0] + p['b1'][1] * Zs[:, 0]) + g1 * sp_w,
        Zs[:, 2] - (p['b2'][0] + p['b2'][1] * Zs[:, 1]) + g2 * sp_w,
        Zs[:, 3] - (p['b3'][0] + p['b3'][1] * Zs[:, 1]) + g3 * sp_w,
    ])
    base = p['c'][None, :] + th @ p['alpha'].T + Ylag @ p['Gamma'].T
    Y = np.zeros((len(Tg), d))
    for j in order:
        mu_j = base[:, j] + Y @ p['B0'][j]
        if p['use_sp'] and j >= 4:
            mu_j = mu_j + sp_w * (Y[:, 2] * p['phi'][j - 4, 0] + Y[:, 3] * p['phi'][j - 4, 1])
        Y[:, j] = mu_j + p['exp_s'][j] * eps[:, j] + (delta_nat / dz_sd[j] if shock_idx == j else 0.0)
    return Z_prev + Y * dz_sd[None, :], np.hstack([Y, Ylag[:, :-d]])

def compute_long_irf(pars, eps_pool, hist_idx, shock_idx, delta_nat, H=120, n_mc=3, seed=42):
    rng = np.random.default_rng(seed)
    Z0 = np.tile(Z_lag1[hist_idx], (n_mc, 1))
    Yl0 = np.tile(Ylag_np[hist_idx], (n_mc, 1))
    N_s = len(Z0)
    draw = rng.integers(0, len(eps_pool), size=(H + 1, N_s, d))
    E = np.stack([eps_pool[draw[:, :, j], j] for j in range(d)], axis=-1)

    Zb, Ylb, Zs_, Yls = Z0.copy(), Yl0.copy(), Z0.copy(), Yl0.copy()
    irf = np.zeros((H + 1, d))
    for h in range(H + 1):
        si = shock_idx if h == 0 else None
        Zb, Ylb = step_np(pars, Zb, Ylb, E[h], shock_idx=si, delta_nat=0.0)
        Zs_, Yls = step_np(pars, Zs_, Yls, E[h], shock_idx=si, delta_nat=delta_nat)
        irf[h] = (Zs_ - Zb).mean(axis=0)
    return irf

# 4. Run Permanent Global vs. Transitory Local Shocks (Warm vs. Cool vs. Linear M1)
T_star_m2 = float(m2.T_star().item())
warm_idx = np.where(Tg_np > T_star_m2)[0]
cool_idx = np.where(Tg_np <= 0.0)[0]       # pre-2000 cool histories stay clearly below T*
p1, p2 = extract_np(m1), extract_np(m2)
H = 120  # 10 years

shocks = [
    ('CO2_+5%',        0,  5.0),  # Permanent +5% global radiative forcing
    ('GlobalT_+0.25C', 1,  0.25), # +0.25 C global warming impulse
    ('usT_+1C',        2,  1.0),  # Local U.S. +1 C heat shock
    ('PDSI_-2',        3, -2.0),  # Local U.S. -2 drought shock
]

irf_warm, irf_cool, irf_lin = {}, {}, {}
print(f"\n=== 2. 10-Year IRFs (Warm n={len(warm_idx)} vs. Cool n={len(cool_idx)} vs. M1 Linear) ===")
for lbl, si, dl in shocks:
    irf_warm[lbl] = compute_long_irf(p2, eps_m2, warm_idx, si, dl, H=H, n_mc=4)
    irf_cool[lbl] = compute_long_irf(p2, eps_m2, cool_idx, si, dl, H=H, n_mc=2)
    irf_lin[lbl]  = compute_long_irf(p1, eps_m1, warm_idx, si, dl, H=H, n_mc=4)
    tbl = pd.DataFrame({
        'Own_W': irf_warm[lbl][[0, 12, 60, 120], si],
        **{f'{mc}_W': irf_warm[lbl][[0, 12, 60, 120], cols.index(mc)] for mc in macro_cols},
        'Inc_C': irf_cool[lbl][[0, 12, 60, 120], 4],
        'Inc_M1': irf_lin[lbl][[0, 12, 60, 120], 4],
        'TP_C': irf_cool[lbl][[0, 12, 60, 120], 7],
    }, index=['h=0', '1y', '5y', '10y']).round(3)
    print(f"\n[{lbl}] (Natural units: % Inc/PCE/CO2, C Temp, pp Rates):\n{tbl.to_string()}")

# 5. Moving-Block Bootstrap 90% Simultaneous sup-t Bands on M2 Warm Regime (B=30 fast; set B=200 for paper)
plot_shocks = [('CO2_+5%', 0, 5.0), ('usT_+1C', 2, 1.0), ('PDSI_-2', 3, -2.0)]
B, block = 30, 12
rng = np.random.default_rng(42)
base_sd = copy.deepcopy(m2.state_dict())
boot_draws = {lbl: [] for lbl, _, _ in plot_shocks}

for b in range(B):
    starts = rng.integers(0, T_eff - block + 1, size=int(np.ceil(T_eff / block)))
    bidx = np.concatenate([np.arange(s, s + block) for s in starts])[:T_eff]
    bt = [x[bidx] for x in tens]
    net = CRSCVecmV2(init_d, use_softplus=True)
    net.load_state_dict(base_sd)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.0)
    net.train()
    for _ in range(100):
        opt.zero_grad()
        loss = net.nll(*bt) + (gamma_pen + 1e-2) * (net.gamma ** 2).mean() + 1e-2 * (net.phi_warm ** 2).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
    net.eval()
    pb = extract_np(net)
    with torch.no_grad():
        eps_b = net.inverse(*bt)[0].numpy()
    ok = True
    tmp = {}
    for lbl, si, dl in plot_shocks:
        arr = compute_long_irf(pb, eps_b, warm_idx, si, dl, H=H, n_mc=2, seed=100 + b)
        if (not np.all(np.isfinite(arr))) or np.max(np.abs(arr)) > 500.0:
            ok = False; break
        tmp[lbl] = arr
    if ok:
        for lbl in tmp:
            boot_draws[lbl].append(tmp[lbl])

boot_arr = {lbl: np.asarray(boot_draws[lbl]) for lbl, _, _ in plot_shocks}
print(f"\n=== 3. Simultaneous 90% sup-t Summary (M2 Warm Regime, valid B={len(boot_arr['CO2_+5%'])}/{B}) ===")
sup_rows, band_cache = [], {}
for lbl, _, _ in plot_shocks:
    pt, dr = irf_warm[lbl], boot_arr[lbl]
    se = dr.std(axis=0, ddof=1)
    band_cache[lbl] = {}
    for mc in macro_cols:
        j = cols.index(mc)
        tmax = np.max(np.abs(dr[:, :, j] - dr[:, :, j].mean(0)) / (se[:, j] + 1e-8), axis=1)
        c90 = float(np.quantile(tmax, 0.90))
        lo, hi = pt[:, j] - c90 * se[:, j], pt[:, j] + c90 * se[:, j]
        sig = [int(h) for h in range(H + 1) if lo[h] > 0 or hi[h] < 0]
        band_cache[lbl][mc] = (se[:, j], c90)
        sup_rows.append({
            'Shock': lbl, 'Resp': mc, '1y': round(pt[12, j], 3), '5y': round(pt[60, j], 3),
            '10y': round(pt[120, j], 3), 'c90': round(c90, 2),
            'Sig_mo': f"{sig[0]}..{sig[-1]} (n={len(sig)})" if sig else "[]"
        })
sup_df = pd.DataFrame(sup_rows)
print(sup_df.to_string(index=False))

# 6. Plot 1: Macro-Bond 10-Year Nonlinear IRFs (Warm vs. Cool vs. Linear M1)
yrs = np.arange(H + 1) / 12.0
s_titles = {'CO2_+5%': 'Permanent Global CO₂ (+5%)', 'usT_+1C': 'Local U.S. Heat (+1 °C)', 'PDSI_-2': 'Local U.S. Drought (-2 PDSI)'}
r_titles = {'W875RX1': 'Real Income (%)', 'PCEPILFE': 'Core PCE Level (%)', 'ACMRNY10': '10Y Exp. Rate (pp)', 'ACMTP10': '10Y Term Prem. (pp)'}

fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.2), sharex=True)
for r_i, (lbl, _, _) in enumerate(plot_shocks):
    for c_i, mc in enumerate(macro_cols):
        ax = axes[r_i, c_i]
        j = cols.index(mc)
        pt = irf_warm[lbl][:, j]
        se_j, c90 = band_cache[lbl][mc]
        ax.fill_between(yrs, pt - c90 * se_j, pt + c90 * se_j, color='#1A73E8', alpha=0.15,
                        label='M2 Warm 90% sup-t' if (r_i == 0 and c_i == 0) else None)
        ax.fill_between(yrs, pt - 1.645 * se_j, pt + 1.645 * se_j, color='#1A73E8', alpha=0.28,
                        label='M2 Warm 90% ptwise' if (r_i == 0 and c_i == 0) else None)
        ax.plot(yrs, pt, color='#1A73E8', lw=2.0, label='M2 Warm (T > T*)' if (r_i == 0 and c_i == 0) else None)
        ax.plot(yrs, irf_cool[lbl][:, j], color='#00897B', lw=1.6, ls=':', label='M2 Cool (T <= 0C)' if (r_i == 0 and c_i == 0) else None)
        ax.plot(yrs, irf_lin[lbl][:, j], color='#D93025', lw=1.3, ls='--', label='M1 Linear VECM' if (r_i == 0 and c_i == 0) else None)
        ax.axhline(0.0, color='black', lw=0.7, ls=':')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        if r_i == 0: ax.set_title(r_titles[mc], fontsize=10.5, fontweight='bold')
        if c_i == 0: ax.set_ylabel(s_titles[lbl], fontsize=9.5, fontweight='bold')
        if r_i == 2: ax.set_xlabel('Years ($h/12$)', fontsize=9.5)

hnd, lab = axes[0, 0].get_legend_handles_labels()
fig.legend(hnd, lab, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.965))
fig.suptitle('Idea 2: Permanent Global Forcing vs. Transitory Local Climate — 10-Year U.S. Macro-Bond IRFs',
             fontsize=12, fontweight='bold', y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.935])
fig.savefig('fig_idea2_macro_irfs.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. Plot 2: Physical Persistence Falsification (Permanent Global vs. Mean-Reverting Local)
fig2, axes2 = plt.subplots(1, 3, figsize=(11.5, 3.2), sharex=True)
phys_specs = [
    ('CO2_+5%', [(0, 'CO₂ (%)', '#1A73E8'), (1, 'Global Temp (°C × 10)', '#D93025', 10.0), (2, 'U.S. Temp (°C × 10)', '#00897B', 10.0)]),
    ('usT_+1C', [(2, 'U.S. Temp (°C)', '#00897B', 1.0), (3, 'PDSI', '#E65100', 1.0)]),
    ('PDSI_-2', [(3, 'PDSI', '#E65100', 1.0), (2, 'U.S. Temp (°C)', '#00897B', 1.0)]),
]
for ax, (lbl, lines) in zip(axes2, phys_specs):
    for item in lines:
        idx_v, nm, col_c = item[0], item[1], item[2]
        mult = item[3] if len(item) > 3 else 1.0
        ax.plot(yrs, irf_warm[lbl][:, idx_v] * mult, color=col_c, lw=2.0, label=nm)
    ax.axhline(0.0, color='black', lw=0.7, ls=':')
    ax.set_title(s_titles[lbl], fontsize=10, fontweight='bold')
    ax.set_xlabel('Years', fontsize=9)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
axes2[0].set_ylabel('Response (Natural Units)', fontsize=9)
fig2.suptitle('Physical Persistence Check: Permanent Global Forcing vs. Transitory Local Shocks', fontsize=11, fontweight='bold', y=1.02)
fig2.tight_layout()
fig2.savefig('fig_idea2_climate_persistence.png', dpi=300, bbox_inches='tight')
plt.show()

with open('idea2_step6_irfs.pkl', 'wb') as f:
    pickle.dump({'m2_eq': m2_eq, 'irf_warm': irf_warm, 'irf_cool': irf_cool, 'irf_lin': irf_lin,
                 'boot_arr': boot_arr, 'sup_df': sup_df}, f)
print("\nSaved idea2_step6_irfs.pkl & plots!")