"""Statistical reblocking analysis for correlated MCMC observables."""

import math

import numpy as np


def flyvbjerg_petersen_reblock(series):
    """Flyvbjerg-Petersen (1989) reblocking error analysis for correlated MCMC energy series.

    Returns dict with mean, naive_se, optimal_se, tau_int (autocorrelation time),
    n_eff, optimal_block_level, and the full reblocking curve.
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    n = len(x)
    if n < 4:
        return {
            "n_samples": int(n),
            "mean": float(np.mean(x)) if n > 0 else float("nan"),
            "naive_se": float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
            "optimal_se": float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
            "tau_int": 1.0,
            "n_eff": float(n),
            "optimal_level": 0,
            "curve": [],
        }

    mean_val = float(np.mean(x))
    cur = x.copy()
    curve = []
    level = 0
    while len(cur) >= 4:
        m = len(cur)
        var_m = float(np.var(cur, ddof=1))
        se = math.sqrt(var_m / m)
        se_err = se / math.sqrt(2.0 * (m - 1))
        curve.append({"level": level, "block_size": 1 << level, "n_blocks": int(m),
                      "se": se, "se_err": se_err})
        m_even = (m // 2) * 2
        cur = 0.5 * (cur[:m_even:2] + cur[1:m_even:2])
        level += 1

    # Wolff / Flyvbjerg-Petersen plateau selection: first level where B^3 > 2 * n * (se/se0)^4
    se0 = max(curve[0]["se"], 1e-30)
    opt_idx = len(curve) - 1
    for idx, entry in enumerate(curve):
        b = entry["block_size"]
        ratio = entry["se"] / se0
        if (b ** 3) > 2.0 * n * (ratio ** 4):
            opt_idx = idx
            break
    # Also avoid noisy tail with < 8 blocks if an earlier plateau exists
    if curve[opt_idx]["n_blocks"] < 8 and len(curve) > 1:
        valid = [i for i, e in enumerate(curve) if e["n_blocks"] >= 8]
        if valid:
            opt_idx = max(valid, key=lambda i: curve[i]["se"])

    opt = curve[opt_idx]
    tau_int = max(1.0, (opt["se"] / se0) ** 2)
    return {
        "n_samples": int(n),
        "mean": mean_val,
        "naive_se": float(se0),
        "optimal_se": float(opt["se"]),
        "optimal_se_err": float(opt["se_err"]),
        "tau_int": float(tau_int),
        "n_eff": float(n / tau_int),
        "optimal_level": int(opt["level"]),
        "optimal_block_size": int(opt["block_size"]),
        "curve": curve,
    }
