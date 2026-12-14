from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr

YEAR, BURN, KEEP = 252, 500, 2000
DAYS = BURN + KEEP
P0, DECAY, TARGET, CAP = 100., .94, .20, 1.50
PROB, COPY, G = .0015, .25, .025
N_FUND, N_VALUE, N_TREND, N_CROWD, N_DEALER = 40, 40, 20, 40, 20
N = N_FUND + N_VALUE + N_TREND + N_CROWD + N_DEALER

VALUE = np.linspace(.03, .09, N_VALUE) / N_VALUE
TREND = np.linspace(.0008, .0020, N_TREND) / N_TREND


@dataclass(frozen=True)


class Scenario:
    group: str
    c: float
    a: float
    b: float
    dealer: float = G
    copy: float = COPY


def phase_counts(c):
    # В первый день позицию пересматривает доля c фондов, остальные делятся поровну.
    n = round(N_FUND * c)
    if n < 8 or n > 40 or (40 - n) % 4 or abs(n / 40 - c) > 1e-10:
        raise ValueError("unbalanced phase design")
    return [n] + [(40 - n) // 4] * 4


def phases(c):
    return np.repeat(np.arange(5), phase_counts(c))


def bs(spot, strike, tau, sigma):
    sigt = sigma * np.sqrt(tau)
    d1 = np.log(spot / strike) / sigt + 0.5 * sigt
    delta = ndtr(d1)
    return spot * delta - strike * ndtr(d1 - sigt), delta


def tape(seeds, ann, steps, copying=COPY, individual=False):
    s = len(seeds)
    f = np.empty((steps, s))
    noise = np.empty_like(f)
    dx = np.empty_like(f)
    day = np.empty(s, dtype=int)
    raw = []
    sd = ann / np.sqrt(YEAR)
    for k, seed in enumerate(seeds):
        r = np.random.default_rng(int(seed))
        day[k] = r.integers(5)
        f[:, k] = np.cumsum(r.normal(0, 0.55 * sd, steps))
        z = r.normal(0, 0.60 * sd / np.sqrt(N_CROWD), (steps, N_CROWD))
        noise[:, k] = z.sum(1)
        raw.append((z, r.random((steps, N_CROWD))))
    u = np.stack([e[1] for e in raw], axis=1)
    mood = np.broadcast_to(np.arange(40) < 20, (s, 40)).copy()
    if individual:
        indiv_z = np.stack([e[0] for e in raw], axis=1)
        indiv_x = np.zeros_like(indiv_z)
    for t in range(steps):
        x = mood.mean(1, keepdims=True)
        changed = u[t] < PROB + copying * np.where(mood, 1.0 - x, x)
        if individual:
            indiv_x[t] = np.where(mood, -1.0, 1.0) * changed / 40
        mood ^= changed
        dx[t] = mood.mean(1) - x[:, 0]
    return (day, f, noise, dx, (indiv_z, indiv_x) if individual else None)


def simulate(scenarios, seeds, ann, steps=DAYS, audit=False, garch=None):
    if not scenarios or not len(seeds) or not ann > 0:
        raise ValueError("positive volatility and non-empty design required")
    ns, n = len(seeds), len(scenarios) * len(seeds)
    if audit and n != 1:
        raise ValueError("select one path for individual ledgers")
    if len({s.copy for s in scenarios}) != 1:
        raise ValueError("separate tapes for different imitation probabilities")

    # При одинаковом seed все расписания получают одни и те же внешние шоки.
    day, f, z, dx, indiv = tape(seeds, ann, steps, scenarios[0].copy, True)
    origin = np.tile(day, len(scenarios))
    a, b, g = [np.repeat([getattr(s, key) for s in scenarios], ns) for key in ("a", "b", "dealer")]
    count = np.repeat([phase_counts(s.c) for s in scenarios], ns, axis=0)
    idx = np.arange(n)
    v = np.full(n, ann * ann)
    lp = np.zeros((steps + 1, n))
    names = ("fund", "hedge", "value", "trend", "crowd", "sigma")
    out = {k: np.empty((steps, n)) for k in names}
    last = np.zeros((n, 5))

    cash_f = np.full_like(last, 100.0)
    strike = np.full((n, 20), P0)
    shares_d = np.zeros_like(strike)
    cash_d = np.full_like(strike, 100.0)

    tau = (3 * np.arange(20)) % 60
    gross = np.zeros((n, 3))
    bank = np.full((n, 3), 100.0)
    residual = np.zeros((n, 2))
    crowd_pos = np.zeros((n, 40))
    crowd_cash = np.full((n, 40), 100.0)
    max_error = np.zeros(n)
    if audit:
        ledger_q, ledger_cash, ledger_hold = [], [], []
        pos = np.zeros(N)
        cash = np.full(N, 100.0)
        pf = phases(scenarios[0].c)
        extra = []

    for t in range(steps):
        spot = P0 * np.exp(lp[t])
        vol = np.sqrt(v)
        out["sigma"][t] = vol

        phase = (t - origin) % 5
        target = a / 40 * np.minimum(CAP, TARGET / vol)
        change = target - last[idx, phase]
        out["fund"][t] = change * count[idx, phase]
        last[idx, phase] = target

        # При погашении дилер выплачивает доход по старому коллу и продаёт новый.
        renew = tau == 0
        flow = np.zeros_like(strike)
        if renew.any():
            if t:
                flow[:, renew] -= np.maximum(spot[:, None] - strike[:, renew], 0.0)
            strike[:, renew] = spot[:, None]
            tau[renew] = 60
        premium, delta = bs(spot[:, None], strike, tau[None, :] / YEAR, vol[:, None])
        if t == 0:
            flow += premium
        else:
            flow[:, renew] += premium[:, renew]
        flow *= g[:, None] / 20
        new_d = g[:, None] * delta / 20
        dq = new_d - shares_d
        out["hedge"][t] = dq.sum(1)
        tau -= 1

        gap = np.tile(f[t], len(scenarios)) - lp[t]
        trend = np.tanh((lp[t] - lp[max(0, t - 5)]) / 0.03)
        out["value"][t] = VALUE.sum() * gap
        out["trend"][t] = TREND.sum() * trend
        out["crowd"][t] = np.tile(z[t], len(scenarios)) + b * np.tile(dx[t], len(scenarios))
        other = np.stack([out[k][t] for k in ("value", "trend", "crowd")], axis=1)

        ret = out["fund"][t] + out["hedge"][t] + other.sum(1)
        lp[t + 1] = lp[t] + ret
        close = P0 * np.exp(lp[t + 1])
        # Доходность текущего дня влияет только на следующую оценку риска.
        if garch is None:
            v = DECAY * v + (1.0 - DECAY) * YEAR * ret**2
        else:
            alpha, beta = garch
            v = (1 - alpha - beta) * ann**2 + alpha * YEAR * ret**2 + beta * v
        cash_f[idx, phase] -= change * close
        cash_d += flow - dq * close[:, None]
        shares_d = new_d
        gross += other
        bank -= other * close[:, None]
        residual[:, 0] -= ret
        residual[:, 1] += ret * close
        cq = (indiv[0][t][None, :, :] + b.reshape(-1, ns, 1) * indiv[1][t][None, :, :]).reshape(n, 40)
        crowd_pos += cq
        crowd_cash -= cq * close[:, None]

        imbalance = residual[:, 0] + gross[:, :2].sum(1) + crowd_pos.sum(1) + (count * last).sum(1) + shares_d.sum(1)
        max_error = np.maximum(max_error, np.abs(imbalance))
        if audit:
            q = np.r_[np.where(pf == phase[0], change[0], 0.0), VALUE * gap[0],
                      TREND * trend[0], indiv[0][t, 0] + b[0] * indiv[1][t, 0], dq[0]]
            pos += q
            cash -= close[0] * q
            cash[-20:] += flow[0]
            ledger_q.append(q)
            ledger_cash.append(cash.copy())
            ledger_hold.append(pos.copy())
            extra.append(np.r_[f[t, 0], phase[0], residual[0], flow.sum(), premium[0], strike[0], tau + 1])

    out.update(log_price=lp, origin=origin, seeds=np.tile(seeds, len(scenarios)))
    out["balance"] = residual[:, 0] + gross.sum(1) + (count * last).sum(1) + shares_d.sum(1)
    out["max_error"] = max_error
    if not np.allclose((crowd_cash - 100.0).sum(1), bank[:, 2] - 100.0, atol=1e-9):
        raise ArithmeticError("Crowd cash ledger mismatch")
    if not np.isfinite(lp).all() or max_error.max() > 1e-10:
        raise ArithmeticError("nonfinite market or failed clearing")
    if audit:
        out.update(orders=np.array(ledger_q), cash=np.array(ledger_cash),
                   positions=np.array(ledger_hold), details=np.array(extra))
        assert np.allclose(cash[:40], cash_f[0, pf]) and np.allclose(cash[-20:], cash_d[0])
        cuts = [40, 80, 100, 140]
        assert np.allclose([sum(x - 100) for x in np.split(cash, cuts)[1:4]], bank[0] - 100)
    return out

# Zhilin Andrew co-wrote this code with ChatGPT, which suggested ideas
# and hypotheses and implemented some of the functions.
