import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from .experiment import OUT, TEST, A, Scenario, reference, batch, BURN, KEEP
from .market import simulate,P0
from .inference import BOOT_DRAWS,BOOT_SEED


def fit_garch(returns):
    x = (returns / np.std(returns, ddof=1))**2

    def objective(params):
        alpha, beta = params
        omega = 1.0 - alpha - beta
        var = lfilter([1.0], [1.0, -beta], omega + alpha * x[:-1], zi=[beta])[0]
        var = np.r_[1.0, var]
        return 0.5 * np.mean(np.log(var) + x / var)

    best = []
    for start in ((0.05, 0.9), (0.15, 0.55), (0.12, 0.87)):
        fit = minimize(objective, start, method="SLSQP", bounds=[(1e-6, 0.999)] * 2,
                       constraints=[{"type": "ineq", "fun": lambda ab: 0.9999 - sum(ab)}],
                       options={"maxiter": 300, "ftol": 1e-13})
        if fit.success:
            best.append(fit)
    if not best:
        raise RuntimeError("No GARCH fit converged")
    return min(best, key=lambda t: t.fun).x


def other_phase_rate(crash, review_crash):
    """Extreme-day frequency (%) on the four non-reference days of each cycle."""
    # Subtract counts to preserve exact ties when comparing two schedules.
    total = np.rint(crash * KEEP / 100)
    review = np.rint(review_crash * KEEP / 100)
    return 100 * (total - review) / (KEEP * 4 // 5)


def extend(b, df):
    series, ann, _ = reference()
    ab = fit_garch(series.loc[:"2011"].to_numpy())
    pd.DataFrame([
        dict(alpha=ab[0], beta=ab[1], omega=(1 - sum(ab)) * ann**2 / 252)
    ]).to_csv(OUT / "garch_fit.csv", index=False)
    ext = batch([Scenario("garch", c, A, b) for c in (0.2, 1.0)], TEST, tuple(ab))
    ext.to_csv(OUT / "garch.csv", index=False)
    draws = np.random.default_rng(BOOT_SEED).integers(len(TEST), size=(BOOT_DRAWS, len(TEST)), dtype=np.int32)
    rows = []
    for label, frame in [("baseline", df[df.group == "main"].copy()), ("garch", ext)]:
        frame["peak_cond"] = 5 * frame.review_crash
        frame["other_cond"] = other_phase_rate(frame.crash, frame.review_crash)
        for k in [
            "crash", "gain", "vol", "lag1", "acf5", "acf5_centered", "acf1", "acf20", "es",
            "stdcrash", "mdd", "fund_gross", "fund_p99", "rms_fund", "review_crash",
            "peak_cond", "other_cond", "sell_crash", "kurt",
        ]:
            panel = frame.pivot(index="seed", columns="c", values=k)
            d = (panel[1.0] - panel[0.2]).to_numpy()
            low, high = np.quantile(d[draws].mean(1), [0.025, 0.975])
            rows.append(dict(model=label, metric=k, low=panel[0.2].mean(), high=panel[1.0].mean(),
                             diff=d.mean(), lo=low, hi=high, pos=(d > 0).sum()))
    pd.DataFrame(rows).to_csv(OUT / "diagnostics.csv", index=False)


def trace(b, seed=10000, c=1.0, destination=OUT):
    _, ann, _ = reference()
    x = simulate([Scenario("main", c, A, b)], [seed], ann, audit=True)
    daily = pd.DataFrame({key: x[key][:, 0] for key in ["sigma", "value", "trend", "crowd", "fund", "hedge"]})
    daily["spot_before"] = P0 * np.exp(x["log_price"][:-1, 0])
    daily["spot_after"] = P0 * np.exp(x["log_price"][1:, 0])
    daily["return"] = np.diff(x["log_price"][:, 0])
    daily["phase"] = x["details"][:, 1].astype(int)
    daily["kept"] = np.arange(len(daily)) >= BURN
    daily.to_csv(destination / f"trace_{seed}_{int(100 * c)}.csv", index_label="day")
    np.savez_compressed(
        destination / f"books_{seed}_{int(100 * c)}.npz",
        **{k: x[k] for k in ["positions", "cash", "orders", "details"]},
    )
    return daily


if __name__=='__main__':
    fit=pd.read_csv(OUT/'fit.csv')
    b=fit.loc[fit.selected==1,'b'].item()
    extend(b,pd.read_csv(OUT/'runs.csv'))
    trace(b)

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
