"""Sprint 1 inference-only improvements for OTel-Decision 1.1 (A0) on Gemma 4 26B-A4B.

All three levers are strictly inference-time, model-agnostic, and configurable so
every component can be ablated independently and fitted exclusively on
non-JevBench development splits:

1. Per-question-type temperature calibration (Noul / Choice / Score) — strictly
   argmax-preserving, fixes overconfidence on proper scoring rules (Brier/NLL/ECE).
2. General-purpose deterministic numeric/date/time/unit pre-pass — computes exact
   verifiable calendar, duration, currency, unit, and arithmetic facts from the
   state/instructions and appends them neutrally before A0's single-pass readout.
3. Cached Top-2 contrastive pairwise suffix reranking — for K >= 3 questions whose
   calibrated confidence is below threshold or whose K=2 option permutations
   disagree, runs one short 2-option head-to-head suffix against the ALREADY-WARM
   state prefix KV cache (zero second prefill).
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
import json
import math
import re
import time
from typing import Any, Sequence

import numpy as np

from .engine import AnyJevEngine, EngineDecision, EngineQuestion, _router_signal_diagnostics
from .service import AskATTSystem1Service, _confidence, _rounded_distribution


# ---------------------------------------------------------------------------
# 1. Per-question-type temperature calibration + proper scoring rule metrics
# ---------------------------------------------------------------------------

def apply_temperature(probs: Sequence[float], temperature: float) -> list[float]:
    """Scale probabilities via softmax(log(p) / T) in float64; preserves argmax for T > 0."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("probs must be a 1-D sequence of length >= 2")
    if temperature == 1.0:
        total = float(arr.sum())
        return (arr / total).tolist() if total > 0 else [1.0 / arr.size] * arr.size
    logp = np.log(np.clip(arr, 1e-30, 1.0)) / float(temperature)
    logp = logp - float(np.max(logp))
    exp_p = np.exp(logp)
    out = exp_p / float(exp_p.sum())
    return out.tolist()


def compute_calibration_metrics(
    probs_list: Sequence[Sequence[float]],
    gold_indices: Sequence[int],
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute accuracy, multiclass Brier, top-1 ECE (10 equal-width bins), and NLL."""
    if len(probs_list) != len(gold_indices):
        raise ValueError("probs_list and gold_indices must have the same length")
    n = len(probs_list)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "brier": 0.0, "ece": 0.0, "nll": 0.0}

    correct = 0
    brier_sum = 0.0
    nll_sum = 0.0
    confs = np.empty(n, dtype=np.float64)
    hits = np.empty(n, dtype=np.float64)

    for i, (probs, y) in enumerate(zip(probs_list, gold_indices)):
        p = np.asarray(probs, dtype=np.float64)
        total = float(p.sum())
        if total > 0.0:
            p = p / total
        pred = int(np.argmax(p))
        hit = 1.0 if pred == int(y) else 0.0
        correct += int(hit)
        confs[i] = float(p[pred])
        hits[i] = hit
        onehot = np.zeros_like(p)
        onehot[int(y)] = 1.0
        brier_sum += float(np.sum((p - onehot) ** 2))
        nll_sum += float(-math.log(max(float(p[int(y)]), 1e-15)))

    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(hits[mask])) - float(np.mean(confs[mask])))

    return {
        "n": n,
        "accuracy": correct / n,
        "brier": brier_sum / n,
        "ece": float(ece),
        "nll": nll_sum / n,
    }


def fit_temperature(
    probs_list: Sequence[Sequence[float]],
    gold_indices: Sequence[int],
    *,
    objective: str = "brier",
    weights: Sequence[float] | None = None,
    t_min: float = 0.25,
    t_max: float = 20.0,
) -> tuple[float, float]:
    """Deterministically fit scalar temperature T > 0 minimizing weighted Brier or NLL."""
    if objective not in {"brier", "nll"}:
        raise ValueError("objective must be 'brier' or 'nll'")
    if len(probs_list) != len(gold_indices) or not probs_list:
        raise ValueError("need non-empty equal-length probs_list and gold_indices")
    w = (
        np.ones(len(probs_list), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    w = w / float(np.sum(w))
    log_rows = [np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-30, 1.0)) for p in probs_list]

    def loss_at(temp: float) -> float:
        total = 0.0
        inv_t = 1.0 / temp
        for wi, logp, y in zip(w, log_rows, gold_indices):
            scaled = logp * inv_t
            scaled = scaled - float(np.max(scaled))
            ex = np.exp(scaled)
            p = ex / float(ex.sum())
            if objective == "nll":
                total += float(wi) * (-math.log(max(float(p[int(y)]), 1e-15)))
            else:
                # Multiclass Brier: sum_k (p_k - 1[k==y])^2 = sum_k p_k^2 - 2*p_y + 1
                total += float(wi) * (float(np.dot(p, p)) - 2.0 * float(p[int(y)]) + 1.0)
        return total

    # Coarse log-spaced scan then golden-section refinement around the minimum.
    grid = np.geomspace(t_min, t_max, 81)
    losses = [loss_at(float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = loss_at(c), loss_at(d)
    for _ in range(40):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = loss_at(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = loss_at(d)
    best_t = 0.5 * (lo + hi)
    return float(best_t), float(loss_at(best_t))


@dataclass(frozen=True)
class TemperatureCalibrator:
    """Per-question-type scalar temperatures for Noul, Choice, and Score."""

    noul: float = 1.0
    choice: float = 1.0
    score: float = 1.0

    def temperature_for(self, kind: str) -> float:
        if kind == "noul":
            return self.noul
        if kind == "score":
            return self.score
        return self.choice

    def is_identity(self) -> bool:
        return self.noul == 1.0 and self.choice == 1.0 and self.score == 1.0

    def calibrate(self, probs: Sequence[float], kind: str) -> list[float]:
        return apply_temperature(probs, self.temperature_for(kind))

    def to_dict(self) -> dict[str, float]:
        return {"noul": self.noul, "choice": self.choice, "score": self.score}


# ---------------------------------------------------------------------------
# 2. General-purpose deterministic numeric / date / time / unit pre-pass
# ---------------------------------------------------------------------------

_MONTH_NAMES = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_WEEKDAY_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

_ISO_DATETIME_RE = re.compile(
    r"\b(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:Z|([+-]\d{2}):?(\d{2}))?\b"
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MDY_TEXT_DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?,\s*(\d{4})\b",
    re.IGNORECASE,
)
_DMY_TEXT_DATE_RE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?,?\s+"
    r"(\d{4})\b",
    re.IGNORECASE,
)
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

_REL_DATE_RE = re.compile(
    r"\b(\d{1,3})\s+(calendar\s+days?|business\s+days?|days?|weeks?)\s+(after|before|from)\s+"
    r"(?:(\d{4}-\d{2}-\d{2})|"
    r"((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?,\s*\d{4}))",
    re.IGNORECASE,
)

_TIME_AMPM_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*(AM|PM)\b", re.IGNORECASE)
_TIME_24H_RE = re.compile(r"(?<![:\d-])([01]?\d|2[0-3]):([0-5]\d)(?![:\d])")

_PCT_OF_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*%\s+of\s+([\$€£])?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"(?:([\$€£])\s*(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)|"
    r"\b(USD|EUR|GBP)\s+(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?))\b"
)
_DATA_UNIT_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(TB|GB|MB|GiB|MiB|TiB)\b"
)

_NUMERIC_CUE_RE = re.compile(
    r"\b(date|day|days|week|weeks|month|year|before|after|within|deadline|due|window|"
    r"hour|hours|minute|minutes|elapsed|duration|late|early|schedule|time|utc|"
    r"total|sum|amount|cost|price|fee|limit|sublimit|deductible|cap|budget|refund|"
    r"usd|eur|gbp|dollar|euro|percent|%|gb|mb|tb|quota|exceed|below|above|under|over|"
    r"remaining|balance|count|difference|between|score|points|threshold|band|average)\b",
    re.IGNORECASE,
)


def _safe_date(y: int, m: int, d: int) -> date | None:
    if not (1900 <= y <= 2100 and 1 <= m <= 12):
        return None
    if not (1 <= d <= calendar.monthrange(y, m)[1]):
        return None
    return date(y, m, d)


def _parse_single_date(text: str) -> date | None:
    m = _ISO_DATE_RE.fullmatch(text.strip())
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _MDY_TEXT_DATE_RE.fullmatch(text.strip())
    if m:
        mon = _MONTH_NAMES.get(m.group(1).lower().rstrip("."))
        if mon:
            return _safe_date(int(m.group(3)), mon, int(m.group(2)))
    return None


def _add_business_days(start: date, n: int) -> date:
    step = 1 if n >= 0 else -1
    rem = abs(n)
    cur = start
    while rem > 0:
        cur += timedelta(days=step)
        if cur.weekday() < 5:
            rem -= 1
    return cur


def _business_days_between(d1: date, d2: date) -> int:
    """Count weekdays strictly after d1 up to and including d2 (for d2 >= d1)."""
    if d2 < d1:
        return -_business_days_between(d2, d1)
    total_days = (d2 - d1).days
    full_weeks, extra = divmod(total_days, 7)
    biz = full_weeks * 5
    start_wd = d1.weekday()
    for offset in range(1, extra + 1):
        if (start_wd + offset) % 7 < 5:
            biz += 1
    return biz


def _extract_dates(text: str) -> list[date]:
    found: list[date] = []
    seen: set[date] = set()

    def _add(dt: date | None) -> None:
        if dt is not None and dt not in seen:
            seen.add(dt)
            found.append(dt)

    for m in _ISO_DATE_RE.finditer(text):
        _add(_safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in _MDY_TEXT_DATE_RE.finditer(text):
        mon = _MONTH_NAMES.get(m.group(1).lower().rstrip("."))
        if mon:
            _add(_safe_date(int(m.group(3)), mon, int(m.group(2))))
    for m in _DMY_TEXT_DATE_RE.finditer(text):
        mon = _MONTH_NAMES.get(m.group(2).lower().rstrip("."))
        if mon:
            _add(_safe_date(int(m.group(3)), mon, int(m.group(1))))
    for m in _SLASH_DATE_RE.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        # Only parse slash dates as MM/DD/YYYY (standard US format) when valid.
        if 1 <= a <= 12 and 1 <= b <= 31:
            _add(_safe_date(y, a, b))
    return found


def _extract_datetimes(text: str) -> list[tuple[str, datetime]]:
    """Extract ISO datetimes normalized to UTC naive minutes when offset is present."""
    out: list[tuple[str, datetime]] = []
    seen: set[str] = set()
    for m in _ISO_DATETIME_RE.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        y, mo, d, hh, mm = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
        ss = int(m.group(6)) if m.group(6) else 0
        base_d = _safe_date(y, mo, d)
        if base_d is None or not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
            continue
        dt = datetime(y, mo, d, hh, mm, ss)
        if m.group(7) and m.group(8):
            sign = 1 if m.group(7).startswith("+") else -1
            oh, om = abs(int(m.group(7))), int(m.group(8))
            dt = dt - timedelta(minutes=sign * (oh * 60 + om))
        seen.add(raw)
        out.append((raw, dt))
    return out


def _extract_clock_times_minutes(text: str) -> list[tuple[str, int]]:
    """Extract distinct clock times (minutes since midnight) when no ISO datetimes dominate."""
    out: list[tuple[str, int]] = []
    seen: set[int] = set()
    for m in _TIME_AMPM_RE.finditer(text):
        hh, mm, ap = int(m.group(1)), int(m.group(2)), m.group(3).upper()
        if not (1 <= hh <= 12 and 0 <= mm <= 59):
            continue
        hh24 = (hh % 12) + (12 if ap == "PM" else 0)
        mins = hh24 * 60 + mm
        if mins not in seen:
            seen.add(mins)
            out.append((m.group(0), mins))
    if not out:
        for m in _TIME_24H_RE.finditer(text):
            hh, mm = int(m.group(1)), int(m.group(2))
            mins = hh * 60 + mm
            if mins not in seen:
                seen.add(mins)
                out.append((m.group(0), mins))
    return out


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val)):,}"
    return f"{val:,.2f}"


def deterministic_numeric_prepass(
    state_text: str,
    question_texts: Sequence[str],
    *,
    max_chars: int = 650,
) -> tuple[str, dict[str, Any]]:
    """Compute neutral, deterministic calendar/time/arithmetic reference facts.

    Returns (possibly augmented state_text, metadata). Leaves plain prose and
    non-numeric tasks completely untouched.
    """
    combined_q = "\n".join(question_texts)
    if not _NUMERIC_CUE_RE.search(combined_q) and not _NUMERIC_CUE_RE.search(state_text[:2000]):
        return state_text, {"applied": False, "facts": []}

    combined = state_text + "\n" + combined_q
    facts: list[str] = []

    # 1. Explicit relative date calculations ("N days/weeks after/before <date>").
    for m in _REL_DATE_RE.finditer(combined):
        n = int(m.group(1))
        unit = m.group(2).lower()
        direction = m.group(3).lower()
        raw_d = m.group(4) or m.group(5)
        base = _parse_single_date(raw_d) if raw_d else None
        if base is None:
            continue
        sign = -1 if direction == "before" else 1
        if "business" in unit:
            target = _add_business_days(base, sign * n)
            facts.append(
                f"{n} business days {direction} {base.isoformat()} ({_WEEKDAY_SHORT[base.weekday()]}) "
                f"= {target.isoformat()} ({_WEEKDAY_SHORT[target.weekday()]})"
            )
        elif "week" in unit:
            target = base + timedelta(days=sign * n * 7)
            facts.append(
                f"{n} weeks {direction} {base.isoformat()} ({_WEEKDAY_SHORT[base.weekday()]}) "
                f"= {target.isoformat()} ({_WEEKDAY_SHORT[target.weekday()]})"
            )
        else:
            target = base + timedelta(days=sign * n)
            facts.append(
                f"{n} days {direction} {base.isoformat()} ({_WEEKDAY_SHORT[base.weekday()]}) "
                f"= {target.isoformat()} ({_WEEKDAY_SHORT[target.weekday()]})"
            )
        if len(facts) >= 4:
            break

    # 2. ISO timestamps elapsed durations.
    dts = _extract_datetimes(combined)
    if 2 <= len(dts) <= 6:
        dts_sorted = sorted(dts, key=lambda pair: pair[1])
        for (r1, t1), (r2, t2) in zip(dts_sorted, dts_sorted[1:]):
            diff_min = (t2 - t1).total_seconds() / 60.0
            if diff_min > 0:
                hrs, mins = divmod(int(round(diff_min)), 60)
                facts.append(f"Elapsed {r1} to {r2}: {hrs}h {mins}m ({diff_min:.1f} min)")
        if len(dts_sorted) > 2:
            span_min = (dts_sorted[-1][1] - dts_sorted[0][1]).total_seconds() / 60.0
            hrs, mins = divmod(int(round(span_min)), 60)
            facts.append(f"Total span {dts_sorted[0][0]} to {dts_sorted[-1][0]}: {hrs}h {mins}m")

    # 3. Calendar dates: weekdays, ordering, and exact day / business-day deltas.
    dates = _extract_dates(combined)
    if 1 <= len(dates) <= 8:
        dates_sorted = sorted(dates)
        if len(dates_sorted) == 1:
            d0 = dates_sorted[0]
            if re.search(r"\b(day of|weekday|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday|business day)\b", combined_q, re.I):
                facts.append(f"Calendar: {d0.isoformat()} is {_WEEKDAY_SHORT[d0.weekday()]}")
        else:
            order_str = " < ".join(f"{d.isoformat()}({_WEEKDAY_SHORT[d.weekday()]})" for d in dates_sorted)
            facts.append(f"Dates sorted: {order_str}")
            for d1, d2 in zip(dates_sorted, dates_sorted[1:]):
                cal_days = (d2 - d1).days
                biz_days = _business_days_between(d1, d2)
                facts.append(
                    f"Gap {d1.isoformat()} to {d2.isoformat()}: {cal_days} calendar days ({biz_days} business days)"
                )
            if len(dates_sorted) > 2 and len(facts) < 8:
                total_cal = (dates_sorted[-1] - dates_sorted[0]).days
                total_biz = _business_days_between(dates_sorted[0], dates_sorted[-1])
                facts.append(
                    f"Total span {dates_sorted[0].isoformat()} to {dates_sorted[-1].isoformat()}: "
                    f"{total_cal} calendar days ({total_biz} business days)"
                )

    # 4. Clock-time intervals (only when no ISO timestamps were found and time cues exist).
    if not dts and re.search(r"\b(time|hour|hours|minute|minutes|schedule|window|slot|before|after|between)\b", combined_q, re.I):
        times = _extract_clock_times_minutes(combined)
        if 2 <= len(times) <= 6:
            times_sorted = sorted(times, key=lambda pair: pair[1])
            deltas = []
            for (r1, m1), (r2, m2) in zip(times_sorted, times_sorted[1:]):
                dm = m2 - m1
                hrs, mins = divmod(dm, 60)
                deltas.append(f"{r1}->{r2}={hrs}h{mins:02d}m")
            facts.append("Time gaps: " + "; ".join(deltas))

    # 5. Explicit percentage-of calculations ("P% of X").
    for m in _PCT_OF_RE.finditer(combined):
        pct = float(m.group(1))
        sym = m.group(2) or ""
        val = float(m.group(3).replace(",", ""))
        res = (pct / 100.0) * val
        facts.append(f"{pct:g}% of {sym}{_format_num(val)} = {sym}{_format_num(res)}")

    # 6. Same-currency line-item totals (conservative: only 2..10 occurrences of a currency).
    by_currency: dict[str, list[float]] = {}
    for m in _CURRENCY_RE.finditer(state_text):
        sym = m.group(1) or m.group(3)
        raw_val = (m.group(2) or m.group(4)).replace(",", "")
        norm_sym = {"$": "USD", "€": "EUR", "£": "GBP"}.get(sym, sym)
        by_currency.setdefault(norm_sym, []).append(float(raw_val))
    for cur, vals in sorted(by_currency.items()):
        if 2 <= len(vals) <= 10:
            total = sum(vals)
            facts.append(
                f"{cur} amounts (n={len(vals)}): sum={_format_num(total)}, "
                f"min={_format_num(min(vals))}, max={_format_num(max(vals))}"
            )

    # 7. Data-size unit normalization when mixed data units or 2..8 values appear.
    data_items: list[tuple[str, float, float]] = []  # (raw, value_gb_decimal, value_gib_binary)
    for m in _DATA_UNIT_RE.finditer(state_text):
        val = float(m.group(1).replace(",", ""))
        unit = m.group(2)
        if unit == "TB":
            gb, gib = val * 1000.0, val * 1024.0
        elif unit == "GB":
            gb, gib = val, val
        elif unit == "MB":
            gb, gib = val / 1000.0, val / 1024.0
        elif unit == "TiB":
            gb, gib = val * 1024.0, val * 1024.0
        elif unit == "GiB":
            gb, gib = val, val
        else:  # MiB
            gb, gib = val / 1024.0, val / 1024.0
        data_items.append((m.group(0), gb, gib))
    if 2 <= len(data_items) <= 8:
        total_gb = sum(x[1] for x in data_items)
        facts.append(
            f"Data sizes in GB (decimal, n={len(data_items)}): sum={_format_num(total_gb)} GB, "
            f"min={_format_num(min(x[1] for x in data_items))} GB, max={_format_num(max(x[1] for x in data_items))} GB"
        )

    # Deduplicate preserving order and enforce strict length budget.
    deduped: list[str] = []
    seen_facts: set[str] = set()
    for f in facts:
        if f not in seen_facts:
            seen_facts.add(f)
            deduped.append(f)

    if not deduped:
        return state_text, {"applied": False, "facts": []}

    header = "\n\n[Computed Reference Facts]\n"
    kept: list[str] = []
    used = len(header)
    for f in deduped:
        line = f"- {f}\n"
        if used + len(line) > max_chars:
            break
        kept.append(f)
        used += len(line)

    if not kept:
        return state_text, {"applied": False, "facts": []}

    block = header + "".join(f"- {f}\n" for f in kept).rstrip("\n")
    return state_text + block, {"applied": True, "facts": kept}


# ---------------------------------------------------------------------------
# 3. Sprint 1 Config + Cached Top-2 Contrastive Reranking Service
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sprint1Config:
    """Configuration for Sprint 1 inference-only levers."""

    enable_numeric_prepass: bool = False
    calibrator: TemperatureCalibrator = field(default_factory=TemperatureCalibrator)
    enable_top2_rerank: bool = False
    top2_conf_threshold: float = 0.85
    top2_trigger_on_order_flip: bool = True
    top2_blend_weight: float = 0.5
    max_numeric_chars: int = 650

    def is_baseline(self) -> bool:
        return (
            not self.enable_numeric_prepass
            and self.calibrator.is_identity()
            and not self.enable_top2_rerank
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enable_numeric_prepass": self.enable_numeric_prepass,
            "calibrator": self.calibrator.to_dict(),
            "enable_top2_rerank": self.enable_top2_rerank,
            "top2_conf_threshold": self.top2_conf_threshold,
            "top2_trigger_on_order_flip": self.top2_trigger_on_order_flip,
            "top2_blend_weight": self.top2_blend_weight,
            "max_numeric_chars": self.max_numeric_chars,
        }


def blend_top2_probabilities(
    base_probs: Sequence[float],
    top1_idx: int,
    top2_idx: int,
    pair_probs: Sequence[float],
    blend_weight: float,
) -> list[float]:
    """Blend calibrated base probabilities with a Top-1 vs Top-2 pairwise distribution.

    Preserves the total mass outside {top1_idx, top2_idx} and blends inside the
    Top-2 subspace in log-probability space with weight `blend_weight` in [0, 1].
    """
    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError("blend_weight must be in [0, 1]")
    p = np.asarray(base_probs, dtype=np.float64).copy()
    total = float(p.sum())
    if total > 0.0:
        p /= total
    q = np.asarray(pair_probs, dtype=np.float64)
    q = np.clip(q, 1e-30, 1.0)
    q = q / float(q.sum())

    pair_mass = float(p[top1_idx] + p[top2_idx])
    if pair_mass <= 0.0:
        return p.tolist()

    base_pair = np.clip(np.array([p[top1_idx], p[top2_idx]], dtype=np.float64) / pair_mass, 1e-30, 1.0)
    log_blend = (1.0 - blend_weight) * np.log(base_pair) + blend_weight * np.log(q)
    log_blend -= float(np.max(log_blend))
    new_pair = np.exp(log_blend)
    new_pair /= float(new_pair.sum())

    p[top1_idx] = pair_mass * float(new_pair[0])
    p[top2_idx] = pair_mass * float(new_pair[1])
    p /= float(p.sum())
    return p.tolist()


def _build_top2_pairwise_question(
    spec: EngineQuestion,
    original_question: dict[str, Any],
    top1_idx: int,
    top2_idx: int,
) -> Any:
    """Create a 2-option contrastive Question comparing only Top-1 vs Top-2."""
    from anyjev import Question

    if spec.kind == "choice":
        opt1, opt2 = spec.options[top1_idx], spec.options[top2_idx]
        criteria = original_question.get("criteria") or {}
        sub_criteria = {opt1: criteria.get(opt1, opt1), opt2: criteria.get(opt2, opt2)}
        base_instr = str(original_question.get("instructions", "")).strip()
        text = (
            f"{base_instr}\n"
            "Focus strictly on the two leading candidates below and choose the better supported one.\n"
            f"Allowed answers and rubric: {json.dumps(sub_criteria, ensure_ascii=False)}"
        )
        return Question.choice(text, [opt1, opt2], name=f"{spec.question_id}__top2")

    # Score (ordered levels): compare only the two leading levels as a 2-way choice.
    criteria_list = original_question.get("criteria") or list(spec.options)
    opt1_label, opt2_label = str(top1_idx), str(top2_idx)
    sub_criteria = {
        opt1_label: criteria_list[top1_idx],
        opt2_label: criteria_list[top2_idx],
    }
    base_instr = str(original_question.get("instructions", "")).strip()
    text = (
        f"{base_instr}\n"
        "Focus strictly on the two leading score levels below and choose the better supported level.\n"
        f"Allowed answers and rubric: {json.dumps(sub_criteria, ensure_ascii=False)}"
    )
    return Question.choice(text, [opt1_label, opt2_label], name=f"{spec.question_id}__top2")


class Sprint1Service:
    """Wraps AskATTSystem1Service + AnyJevEngine with opt-in Sprint 1 inference levers."""

    def __init__(
        self,
        service: AskATTSystem1Service,
        config: Sprint1Config | None = None,
    ) -> None:
        self.service = service
        self.config = config or Sprint1Config()

    def evaluate(
        self,
        payload: dict[str, Any],
        config: Sprint1Config | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = config or self.config
        if cfg.is_baseline():
            resp, meta = self.service.evaluate(payload)
            meta["sprint1"] = {
                "numeric_prepass_applied": False,
                "numeric_facts_count": 0,
                "calibrated": False,
                "top2_reranked_questions": [],
            }
            return resp, meta

        model_value = payload.get("model") if isinstance(payload, dict) else None
        requested_model = model_value.strip().lower() if isinstance(model_value, str) else ""
        version = next(
            (
                candidate
                for candidate in ("0.8", "0.7", "0.6", "0.5", "0.4", "0.3", "0.2", "0.1")
                if requested_model.endswith(f"v{candidate}")
            ),
            "0.3",
        )
        state, questions, originals = self.service._validate_and_compile(
            payload, numeric_readout=version == "0.5"
        )

        # Lever 2: Optional deterministic numeric/date/time pre-pass.
        numeric_meta: dict[str, Any] = {"applied": False, "facts": []}
        effective_state = state
        if cfg.enable_numeric_prepass:
            effective_state, numeric_meta = deterministic_numeric_prepass(
                state,
                [q.text for q in questions],
                max_chars=cfg.max_numeric_chars,
            )

        engine = self.service.engine
        if not isinstance(engine, AnyJevEngine):
            # Fallback for non-AnyJevEngine mocks/fakes in unit tests.
            decisions, metadata = engine.decide(effective_state, questions, version=version)
            raw_probs_by_id = {d.question_id: list(d.probabilities) for d in decisions}
            cal_probs_by_id = {
                d.question_id: cfg.calibrator.calibrate(d.probabilities, d.kind)
                for d in decisions
            }
            reranked: list[str] = []
            top2_details: dict[str, Any] = {}
        else:
            decisions, metadata, raw_probs_by_id, cal_probs_by_id, reranked, top2_details = (
                self._decide_with_shared_kv(
                    engine, effective_state, questions, originals, version=version, cfg=cfg
                )
            )

        # Assemble exact TypeSafe-compatible response using final calibrated/reranked probabilities.
        by_id = {d.question_id: d for d in decisions}
        answers: dict[str, dict[str, Any]] = {}
        for question in questions:
            decision = by_id[question.question_id]
            probabilities = list(cal_probs_by_id[question.question_id])
            if question.kind == "noul":
                answers[question.question_id] = {
                    "type": "noul",
                    "noul": round(probabilities[0], 12),
                    "level": decision.level,
                }
                continue
            if question.kind == "choice":
                labels = list(question.options)
                distribution = _rounded_distribution(labels, probabilities)
                winner = max(labels, key=distribution.__getitem__)
                answers[question.question_id] = {
                    "type": "choice",
                    "choice": winner,
                    "probabilities": distribution,
                    "confidence": round(_confidence(distribution.values()), 12),
                    "level": decision.level,
                }
                continue
            labels = [str(index) for index in range(len(question.options))]
            distribution = _rounded_distribution(labels, probabilities)
            expected = sum(index * distribution[str(index)] for index in range(len(labels)))
            answers[question.question_id] = {
                "type": "score",
                "score": round(expected, 12),
                "legend": originals[question.question_id]["criteria"],
                "probabilities": distribution,
                "confidence": round(_confidence(distribution.values()), 12),
                "level": decision.level,
            }

        response = {
            "model": engine.model_name,
            "answers": answers,
            "usage": {
                "input_tokens": metadata["input_tokens"],
                "output_tokens": metadata["output_tokens"],
            },
            "askatt": {
                "version": version,
                "backend": metadata["backend"],
                "level": metadata["level"],
                "prior": metadata["prior"],
                "shared_prefix": metadata["shared_prefix"],
                "prefill_input_tokens": metadata["prefill_input_tokens"],
                "prompt_evaluations": metadata["prompt_evaluations"],
                "sprint1": {
                    "numeric_prepass_applied": bool(numeric_meta["applied"]),
                    "numeric_facts_count": len(numeric_meta["facts"]),
                    "calibrated": not cfg.calibrator.is_identity(),
                    "top2_reranked_questions": reranked,
                },
            },
        }
        metadata["sprint1"] = {
            "numeric_prepass_applied": bool(numeric_meta["applied"]),
            "numeric_facts": numeric_meta["facts"],
            "calibrated": not cfg.calibrator.is_identity(),
            "temperatures": cfg.calibrator.to_dict(),
            "top2_reranked_questions": reranked,
            "top2_details": top2_details,
            "raw_probabilities": raw_probs_by_id,
        }
        return response, metadata

    def _decide_with_shared_kv(
        self,
        engine: AnyJevEngine,
        state: str,
        questions: Sequence[EngineQuestion],
        originals: dict[str, dict[str, Any]],
        *,
        version: str,
        cfg: Sprint1Config,
    ) -> tuple[
        list[EngineDecision],
        dict[str, Any],
        dict[str, list[float]],
        dict[str, list[float]],
        list[str],
        dict[str, Any],
    ]:
        """Run base A0 pass + optional cached Top-2 pairwise pass inside ONE request KV scope."""
        with engine._lock:
            engine._load()
            assert engine._backend is not None
            decider = engine._deciders.get(version)
            if decider is None:
                decider = engine._new_decider(engine._backend, version=version)
                engine._deciders[version] = decider

            raw_backend = engine._raw_backend
            original_auto = getattr(raw_backend, "auto_suffix_batching", None)
            original_budget = getattr(raw_backend, "branch_cache_budget_bytes", None)
            original_cap = getattr(raw_backend, "auto_suffix_batch_cap", None)
            original_strategy = getattr(raw_backend, "suffix_batch_strategy", None)
            original_padding = getattr(raw_backend, "max_padding_ratio", None)
            original_local_plans = getattr(raw_backend, "request_local_plan_cache", None)
            if original_auto is not None:
                raw_backend.auto_suffix_batching = version in {"0.3", "0.5", "0.6", "0.7", "0.8"}
            if version in {"0.3", "0.5", "0.6", "0.7", "0.8"} and original_budget is not None:
                raw_backend.branch_cache_budget_bytes = engine.phase3_branch_cache_budget_bytes
            if version in {"0.7", "0.8"}:
                if original_cap is not None:
                    raw_backend.auto_suffix_batch_cap = engine.v07_suffix_batch_cap
                if original_strategy is not None:
                    raw_backend.suffix_batch_strategy = engine.v07_suffix_batch_strategy
                if original_padding is not None:
                    raw_backend.max_padding_ratio = engine.v07_max_padding_ratio
                if original_local_plans is not None:
                    raw_backend.request_local_plan_cache = True

            tracking = engine._backend
            tracking.reset_counters()
            stats_before = dict(decider.stats)
            typed = [
                engine._to_anyjev_question(q, numeric=version == "0.5")
                for q in questions
            ]
            request_backend = getattr(tracking, "_backend", tracking)
            begin_request = getattr(request_backend, "begin_request", None)
            end_request = getattr(request_backend, "end_request", None)

            reranked_ids: list[str] = []
            top2_details: dict[str, Any] = {}
            raw_probs_by_id: dict[str, list[float]] = {}
            cal_probs_by_id: dict[str, list[float]] = {}

            started = time.perf_counter()
            if callable(begin_request):
                begin_request()
            try:
                base_results = decider.decide(state, typed)
                base_by_id = {d.question.id: d for d in base_results}

                pairwise_questions = []
                pairwise_meta: list[tuple[EngineQuestion, int, int, list[float], str]] = []

                for q in questions:
                    dec = base_by_id[q.question_id]
                    raw_p = [float(v) for v in dec.probs]
                    raw_probs_by_id[q.question_id] = raw_p
                    cal_p = cfg.calibrator.calibrate(raw_p, q.kind)
                    cal_probs_by_id[q.question_id] = cal_p

                    if cfg.enable_top2_rerank and q.kind in {"choice", "score"} and len(cal_p) >= 3:
                        order = np.argsort(np.asarray(cal_p, dtype=np.float64))[::-1]
                        top1_idx, top2_idx = int(order[0]), int(order[1])
                        top1_conf = float(cal_p[top1_idx])
                        diag = _router_signal_diagnostics(dec)
                        order_flip = float(diag.get("order_flip_l0") or 0.0)
                        reason = None
                        if top1_conf < cfg.top2_conf_threshold:
                            reason = f"low_cal_conf:{top1_conf:.4f}"
                        elif cfg.top2_trigger_on_order_flip and order_flip > 0.0:
                            reason = f"order_flip:{order_flip:.4f}"
                        if reason is not None:
                            pw_q = _build_top2_pairwise_question(
                                q, originals[q.question_id], top1_idx, top2_idx
                            )
                            pairwise_questions.append(pw_q)
                            pairwise_meta.append((q, top1_idx, top2_idx, cal_p, reason))

                if pairwise_questions:
                    pw_results = decider.decide(state, pairwise_questions)
                    for (q, top1_idx, top2_idx, cal_p, reason), pw_dec in zip(
                        pairwise_meta, pw_results
                    ):
                        pw_raw = [float(v) for v in pw_dec.probs]
                        pw_cal = cfg.calibrator.calibrate(pw_raw, "choice")
                        blended = blend_top2_probabilities(
                            cal_p, top1_idx, top2_idx, pw_cal, cfg.top2_blend_weight
                        )
                        cal_probs_by_id[q.question_id] = blended
                        reranked_ids.append(q.question_id)
                        top2_details[q.question_id] = {
                            "reason": reason,
                            "top1_idx": top1_idx,
                            "top2_idx": top2_idx,
                            "pair_raw": pw_raw,
                            "pair_cal": pw_cal,
                        }
            finally:
                if callable(end_request):
                    end_request()
                if original_auto is not None:
                    raw_backend.auto_suffix_batching = original_auto
                if original_budget is not None:
                    raw_backend.branch_cache_budget_bytes = original_budget
                if original_cap is not None:
                    raw_backend.auto_suffix_batch_cap = original_cap
                if original_strategy is not None:
                    raw_backend.suffix_batch_strategy = original_strategy
                if original_padding is not None:
                    raw_backend.max_padding_ratio = original_padding
                if original_local_plans is not None:
                    raw_backend.request_local_plan_cache = original_local_plans

            elapsed = time.perf_counter() - started
            decisions = [
                EngineDecision(
                    question_id=q.question_id,
                    kind=q.kind,
                    probabilities=tuple(cal_probs_by_id[q.question_id]),
                    level=base_by_id[q.question_id].level,
                    diagnostics=_router_signal_diagnostics(base_by_id[q.question_id]),
                )
                for q in questions
            ]
            stats_delta = {
                key: int(decider.stats.get(key, 0) - stats_before.get(key, 0))
                for key in decider.stats
            }
            metadata = {
                "backend": engine.backend_kind,
                "level": engine.level,
                "prior": engine.prior,
                "shared_prefix": engine.shared_prefix,
                "version": version,
                "input_tokens": tracking.logical_input_tokens,
                "prefill_input_tokens": tracking.prefill_input_tokens,
                "output_tokens": 0,
                "prompt_evaluations": tracking.prompt_evaluations,
                "inference_seconds": elapsed,
                "decider_stats": stats_delta,
            }
            return (
                decisions,
                metadata,
                raw_probs_by_id,
                cal_probs_by_id,
                reranked_ids,
                top2_details,
            )
