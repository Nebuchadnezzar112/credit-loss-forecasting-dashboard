"""
capital_bridge.py - deterministic capital impact bridge (Section 3.16). Pure Python, no ML.

Converts a baseline and a stressed path of predicted CLRs into illustrative capital effects:

    incremental impairment(H) = sum_{q=1..H} (stressed CLR_q - baseline CLR_q) x starting gross loans
    post-stress CET1          = CET1_0 - incremental impairment x (1 - tax) x (1 - add-back)
                                + pre-provision profit x (1 - tax)
    post-stress CET1 ratio    = post-stress CET1 / (RWA_0 x (1 + RWA growth))

CLR paths are given in ANNUALISED basis points (the models' unit) and converted to quarterly rates with
bps / 4 / 10,000. Defaults: tax 25%, RWA growth 0%, H = 4, add-back 0, pre-provision profit 0.
- add_back: share of the after-tax incremental impairment added back to CET1 (e.g. IFRS 9 transitional
  arrangements, CRR Art. 473a); 0 = full pass-through.
- pre_provision_profit: cumulative pre-tax pre-provision profit over the horizon (same currency as CET1), taxed at
  the same rate; 0 = none (the conservative stress-test convention used here).
A negative incremental impairment (stressed path below baseline) raises CET1; it is handled the same way.

Static balance sheet: gross loans and RWA are held at their starting values (RWA growth is a stress add-on).

Every result carries LABEL. These are illustrative sensitivity estimates, not regulatory capital assessments.
"""

from dataclasses import dataclass, asdict
from itertools import product

LABEL = "Illustrative sensitivity estimate - not a regulatory capital assessment"
TAX_GRID = (0.0, 0.15, 0.25, 0.30)
RWA_GROWTH_GRID = (0.0, 0.05, 0.10)
H_GRID = (4, 8, 12)


class BridgeInputError(ValueError):
    """Raised when bridge inputs are invalid; the message says which input and why."""


def bps_ann_to_quarterly_rate(bps):
    """Annualised basis points -> quarterly rate (decimal): bps / 4 / 10,000."""
    return bps / 4.0 / 10_000.0


def _num(name, value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise BridgeInputError(f"{name} must be a number, got {value!r}") from None
    if v != v or v in (float("inf"), float("-inf")):
        raise BridgeInputError(f"{name} must be finite, got {value!r}")
    return v


def validate_inputs(gross_loans, cet1, rwa, tax=0.25, rwa_growth=0.0, horizon=4, add_back=0.0,
                    pre_provision_profit=0.0):
    """Check bridge inputs; raise BridgeInputError with a readable message, else return cleaned values."""
    gl, c, r = _num("gross_loans", gross_loans), _num("cet1", cet1), _num("rwa", rwa)
    t, g, a = _num("tax", tax), _num("rwa_growth", rwa_growth), _num("add_back", add_back)
    ppp = _num("pre_provision_profit", pre_provision_profit)
    if gl < 0:
        raise BridgeInputError(f"gross_loans (exposure) must be >= 0, got {gl}")
    if c < 0:
        raise BridgeInputError(f"cet1 must be >= 0, got {c}")
    if r <= 0:
        raise BridgeInputError(f"rwa must be > 0, got {r}")
    if not 0 <= t <= 1:
        raise BridgeInputError(f"tax must be between 0 and 1 (e.g. 0.25 for 25%), got {t}")
    if not 0 <= a <= 1:
        raise BridgeInputError(f"add_back must be between 0 and 1, got {a}")
    if 1 + g <= 0:
        raise BridgeInputError(f"rwa_growth must be > -1 (RWA must stay positive), got {g}")
    if isinstance(horizon, bool) or int(horizon) != horizon or not 1 <= int(horizon) <= 12:
        raise BridgeInputError(f"horizon must be a whole number of quarters between 1 and 12, got {horizon!r}")
    return gl, c, r, t, g, int(horizon), a, ppp


def _paths(baseline_bps, stressed_bps, horizon):
    b, s = list(baseline_bps), list(stressed_bps)
    for name, p in (("baseline_clr_bps", b), ("stressed_clr_bps", s)):
        if len(p) < horizon:
            raise BridgeInputError(f"{name} has {len(p)} quarters but horizon is {horizon}")
        for i, v in enumerate(p[:horizon], start=1):
            _num(f"{name} quarter {i}", v)
    return [float(v) for v in b[:horizon]], [float(v) for v in s[:horizon]]


@dataclass
class BridgeResult:
    horizon: int
    tax: float
    rwa_growth: float
    add_back: float
    pre_provision_profit: float
    gross_loans: float
    cet1_start: float
    rwa_start: float
    cet1_ratio_start: float
    cumulative_clr_baseline: float     # sum of quarterly rates over the horizon (decimal)
    cumulative_clr_stressed: float
    incremental_impairment: float
    cet1_post: float
    rwa_post: float
    cet1_ratio_post: float
    cet1_ratio_change_pp: float        # percentage points
    label: str = LABEL

    def as_dict(self):
        return asdict(self)


def capital_impact(baseline_clr_bps, stressed_clr_bps, gross_loans, cet1, rwa, tax=0.25, rwa_growth=0.0,
                   horizon=4, add_back=0.0, pre_provision_profit=0.0):
    """Capital impact of a stressed vs baseline CLR path (annualised bps per quarter) over `horizon` quarters."""
    gl, c, r, t, g, h, a, ppp = validate_inputs(gross_loans, cet1, rwa, tax, rwa_growth, horizon, add_back,
                                                pre_provision_profit)
    b, s = _paths(baseline_clr_bps, stressed_clr_bps, h)
    cum_b = sum(bps_ann_to_quarterly_rate(v) for v in b)
    cum_s = sum(bps_ann_to_quarterly_rate(v) for v in s)
    incr = (cum_s - cum_b) * gl
    cet1_post = c - incr * (1 - t) * (1 - a) + ppp * (1 - t)
    rwa_post = r * (1 + g)
    ratio0, ratio1 = c / r, cet1_post / rwa_post
    return BridgeResult(h, t, g, a, ppp, gl, c, r, ratio0, cum_b, cum_s, incr, cet1_post, rwa_post, ratio1,
                        (ratio1 - ratio0) * 100)


def capital_impact_from_cumulative(cum_clr_baseline, cum_clr_stressed, gross_loans, cet1, rwa, tax=0.25,
                                   rwa_growth=0.0, horizon=4, add_back=0.0, pre_provision_profit=0.0):
    """Same bridge from cumulative CLRs over the horizon (decimals, e.g. 0.005 = 0.50%), spread evenly over the
    quarters. Matches the Section 3.16 worked example."""
    h = validate_inputs(gross_loans, cet1, rwa, tax, rwa_growth, horizon, add_back, pre_provision_profit)[5]
    to_bps = lambda cum: [cum / h * 4 * 10_000] * h
    return capital_impact(to_bps(_num("cum_clr_baseline", cum_clr_baseline)),
                          to_bps(_num("cum_clr_stressed", cum_clr_stressed)),
                          gross_loans, cet1, rwa, tax, rwa_growth, h, add_back, pre_provision_profit)


def sensitivity_grid(baseline_clr_bps, stressed_clr_bps, gross_loans, cet1, rwa, add_back=0.0,
                     pre_provision_profit=0.0, taxes=TAX_GRID, rwa_growths=RWA_GROWTH_GRID, horizons=H_GRID):
    """Bridge results over tax x RWA growth x horizon (default 4 x 3 x 3 = 36 rows), as a list of dicts.
    Horizons longer than the supplied paths are skipped."""
    n = min(len(list(baseline_clr_bps)), len(list(stressed_clr_bps)))
    rows = []
    for t, g, h in product(taxes, rwa_growths, horizons):
        if h > n:
            continue
        rows.append(capital_impact(baseline_clr_bps, stressed_clr_bps, gross_loans, cet1, rwa, t, g, h, add_back,
                                   pre_provision_profit).as_dict())
    return rows
