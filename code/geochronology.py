

import numpy as np
import pandas as pd
from scipy.stats import t, chi2



def calculate_cluster_stats(
        df, 
        age_col='age', 
        error_col='error'
        ):

    ages = df[age_col].to_numpy()
    errors = df[error_col].to_numpy()
    n = int(ages.size)
    degf = max(n-1, 1)

    # weighted mean age...
    w = 1.0 / (errors ** 2)   # inverse-variance weights
    w_sum = np.sum(w)
    wma = np.average(ages, weights=w)

    # internal standard error of mean (analytical uncertainty only, 1sig)
    sem_internal = np.sqrt(1.0 / w_sum)

    # goodness of fit test...
    residuals = ages - wma
    chi2_stat = float(np.dot(w, residuals**2))
    p_val = chi2.sf(chi2_stat, degf)

    # mean square weighted deviation (MSWD)...
    mswd = chi2_stat / degf
    mswd_lower = chi2.ppf(0.025, degf) / degf
    mswd_upper = chi2.ppf(0.975, degf) / degf
    if mswd < mswd_lower:
        dispersion = 'underdispersed'
    elif mswd > mswd_upper:
        dispersion = 'overdispersed'
    else:
        dispersion = 'acceptable'

    # 95% confidence interval...
    # NOTE: Isoplot inflates final SEM by sqrt(MSWD) IF p_val < 0.15
    if p_val < 0.15:
        tcrit = t.ppf(0.975, degf)
        ci95 = tcrit * sem_internal * np.sqrt(mswd)
    else:
        ci95 = 1.96 * sem_internal

    # output stats...
    out = {
        "wma_age": wma,
        "ci95": ci95,
        "n": n,
        "mswd": mswd,
        "chi2": chi2_stat,
        "p_value": p_val,
        "sem_internal": sem_internal,
        "mswd_crit_low": mswd_lower,
        "mswd_crit_hi": mswd_upper,
        "mswd_dispersion": dispersion
        }

    return pd.DataFrame(out, index=[0])



def summarize_cluster_stats(
        df, 
        zone_col='analysis_zone', 
        cluster_col='label', 
        min_dates=3
        ):

    results = []

    for (zone, label), subset in df.groupby([zone_col, cluster_col]):

        if (label == -1) or (len(subset) < min_dates):
            continue

        stats = calculate_cluster_stats(subset)
        stats.insert(0, 'label', label)
        stats.insert(0, 'analysis_zone', zone)

        results.append(stats)

    return pd.concat(results, ignore_index=True)