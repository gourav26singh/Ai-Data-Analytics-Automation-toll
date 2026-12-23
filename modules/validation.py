"""Universal domain detection, semantic type inference, multi-level duplicate/outlier/date checks, and business-rule validation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

MISSING_MARKERS = {
    "",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "<na>",
    "unknown",
    "missing",
    "not available",
    "-",
    "?",
}

_DOMAIN_KEYWORDS: dict[str, set[str]] = {
    "Sales": {"revenue", "sales", "order", "product", "customer", "discount", "margin", "profit", "region", "units", "qty", "quantity", "price"},
    "Finance": {"revenue", "expense", "expenses", "profit", "cash_flow", "cashflow", "budget", "actual", "ledger", "invoice", "tax", "balance"},
    "HR": {"employee", "emp_id", "salary", "attrition", "hire_date", "leave_date", "department", "job_role", "performance", "experience", "tenure"},
    "Marketing": {"impression", "impressions", "clicks", "ctr", "conversion", "conversions", "roas", "spend", "campaign", "cac", "channel"},
    "Sports": {"team", "player", "match", "score", "goals", "points", "wins", "losses", "ranking", "innings", "runs", "wickets", "assists"},
    "Healthcare": {"patient", "diagnosis", "treatment", "hospital", "doctor", "heart_rate", "blood_pressure", "bmi", "medication"},
    "Education": {"student", "grade", "gpa", "course", "exam", "attendance", "school", "university", "marks"},
    "E-commerce": {"cart", "checkout", "sku", "wishlist", "shipping", "delivery", "order_status", "payment_method"},
    "Logistics": {"shipment", "warehouse", "freight", "carrier", "tracking", "origin", "destination", "transit"},
    "Manufacturing": {"defect", "batch", "machine", "downtime", "yield", "production", "assembly", "shift"},
    "Banking": {"account", "loan", "credit", "debit", "interest", "branch", "kyc", "deposit", "withdrawal"},
    "Insurance": {"policy", "claim", "premium", "deductible", "coverage", "underwriting", "beneficiary"},
}

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_URL_RE = re.compile(r"^https?://[^\s]+$", re.IGNORECASE)
_PHONE_RE = re.compile(r"^(?:\+\d{1,3}[\s\-]?)?(?:\(\d{2,5}\)[\s\-]?)?\d{3,5}[\s\-]\d{3,5}(?:[\s\-]\d{2,5})?$|^\+\d{8,15}$")
_CURRENCY_RE = re.compile(
    r"^[₹$€£¥]\s*-?[\d,]+(?:\.\d+)?[KkMm]?$|^-?[\d,]+(?:\.\d+)?[KkMm]$|^-?[\d,]+(?:\.\d+)?\s*(?:USD|INR|EUR|GBP)$",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"^-?\d+(?:\.\d+)?\s*%$")
_AMBIGUOUS_SLASH_DATE_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?)?$")
_TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?$")

_WORD_UNITS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_WORD_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}


def parse_number_words(text: str) -> float | None:
    """Parse English number words (e.g., 'twenty five', 'one hundred', 'negative five', 'three point five')."""
    if not text or not isinstance(text, str):
        return None
    cleaned = re.sub(r"[-]+", " ", text.strip().lower())
    cleaned = re.sub(r"\band\b", " ", cleaned)
    tokens = cleaned.split()
    if not tokens:
        return None

    sign = 1.0
    if tokens[0] in {"negative", "minus"}:
        sign = -1.0
        tokens = tokens[1:]
        if not tokens:
            return None

    if "point" in tokens:
        idx = tokens.index("point")
        int_tokens = tokens[:idx]
        dec_tokens = tokens[idx + 1 :]
        if not dec_tokens:
            return None
        int_val = _parse_int_word_tokens(int_tokens) if int_tokens else 0
        if int_val is None:
            return None
        dec_digits: list[str] = []
        for dt in dec_tokens:
            if dt in _WORD_UNITS and _WORD_UNITS[dt] < 10:
                dec_digits.append(str(_WORD_UNITS[dt]))
            elif dt.isdigit():
                dec_digits.append(dt)
            else:
                return None
        return sign * float(f"{int_val}.{''.join(dec_digits)}")

    val = _parse_int_word_tokens(tokens)
    return sign * float(val) if val is not None else None


def _parse_int_word_tokens(tokens: list[str]) -> int | None:
    current = 0
    total = 0
    for tok in tokens:
        if tok in _WORD_UNITS:
            current += _WORD_UNITS[tok]
        elif tok in _WORD_TENS:
            current += _WORD_TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        elif tok in {"thousand", "million", "billion"}:
            scale = _WORD_SCALES[tok]
            total += (current or 1) * scale
            current = 0
        else:
            return None
    return total + current


def parse_flexible_number(val: Any, as_fraction_pct: bool = False) -> float | None:
    """Parse numeric values, formatted currency/thousands/percentages, and English number words."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        return float(val)

    s = str(val).strip()
    if not s or s.lower() in MISSING_MARKERS:
        return None

    # Percentage
    if _PERCENT_RE.match(s):
        num = float(s[:-1].strip())
        return num / 100.0 if as_fraction_pct else num

    # Currency / thousands / K-M suffix
    if re.match(r"^[₹$€£¥]?\s*-?[\d,]+(?:\.\d+)?[KkMm]?(?:\s*(?:USD|INR|EUR|GBP))?$", s, re.I):
        cleaned = re.sub(r"[₹$€£¥,\s]|(?:USD|INR|EUR|GBP)$", "", s, flags=re.I)
        mult = 1.0
        if cleaned.lower().endswith("k"):
            mult = 1000.0
            cleaned = cleaned[:-1]
        elif cleaned.lower().endswith("m"):
            mult = 1_000_000.0
            cleaned = cleaned[:-1]
        try:
            return float(cleaned) * mult
        except ValueError:
            return None

    # Word numbers
    return parse_number_words(s)


def is_text_series(series: pd.Series) -> bool:
    """Return True for object/string/Categorical columns (pandas 2.x & 3.0 safe)."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    return bool(
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def count_missing_with_markers(series: pd.Series) -> int:
    """Count native nulls plus string missing markers (N/A, NULL, Unknown, etc.)."""
    native_missing = int(series.isna().sum())
    if not is_text_series(series):
        return native_missing
    non_null = series.dropna().astype(str).str.strip().str.lower()
    marker_missing = int(non_null.isin(MISSING_MARKERS).sum())
    return native_missing + marker_missing


def detect_domains(df: pd.DataFrame) -> dict[str, Any]:
    """Automatically detect probable business domain(s) from column names and value patterns."""
    if df.empty and len(df.columns) == 0:
        return {"primary_domain": "General Dataset", "detected_domains": ["General Dataset"], "scores": {}}

    tokens: set[str] = set()
    for col in df.columns:
        norm = re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_")
        tokens.add(norm)
        tokens.update(norm.split("_"))

    scores: dict[str, int] = {}
    for domain, kw_set in _DOMAIN_KEYWORDS.items():
        hits = sum(1 for kw in kw_set if kw in tokens)
        if hits > 0:
            scores[domain] = hits

    if not scores:
        return {"primary_domain": "General Dataset", "detected_domains": ["General Dataset"], "scores": {}}

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    top_score = ranked[0][1]
    if top_score < 2:
        return {"primary_domain": "General Dataset", "detected_domains": ["General Dataset"], "scores": dict(ranked)}

    multi = [dom for dom, sc in ranked if sc >= max(2, top_score - 1)]
    return {
        "primary_domain": ranked[0][0],
        "detected_domains": multi,
        "scores": dict(ranked),
    }


def detect_semantic_type(col_name: str, series: pd.Series, total_rows: int) -> str:
    """Infer rich semantic type (Integer, Currency, Percentage, Identifier, Email, Date, etc.)."""
    col_l = re.sub(r"[^a-z0-9]+", "_", str(col_name).lower()).strip("_")

    if pd.api.types.is_bool_dtype(series):
        return "Boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "Datetime"

    # Identifier / Geo / Contact name hints (preserve leading zeros & never coerce to measure)
    if any(k in col_l for k in ("email", "e_mail")):
        return "Email"
    if any(k in col_l for k in ("phone", "mobile", "tel")):
        return "Phone number"
    if any(k in col_l for k in ("url", "website", "link")):
        return "URL"
    if any(k in col_l for k in ("city", "state", "country", "region", "zip", "postal", "latitude", "longitude", "geo")):
        if pd.api.types.is_numeric_dtype(series) and any(k in col_l for k in ("zip", "postal")):
            return "Geographic information"
        if not pd.api.types.is_numeric_dtype(series):
            return "Geographic information"
    if re.search(r"(?:^|_)(?:id|code|sku|ssn|passport)(?:$|_)", col_l):
        return "Identifier"

    if pd.api.types.is_numeric_dtype(series):
        if any(k in col_l for k in ("pct", "percent", "rate", "ctr", "margin")):
            return "Percentage"
        if any(k in col_l for k in ("revenue", "salary", "price", "cost", "amount", "spend", "profit", "expense", "budget")):
            return "Currency"
        if pd.api.types.is_integer_dtype(series):
            return "Integer"
        return "Float"

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[~non_null.str.lower().isin(MISSING_MARKERS)]
    if non_null.empty:
        return "String"

    sample = non_null.head(200)
    if float(sample.map(lambda v: bool(_EMAIL_RE.match(v))).mean()) >= 0.7:
        return "Email"
    if float(sample.map(lambda v: bool(_URL_RE.match(v))).mean()) >= 0.7:
        return "URL"
    # Date detection on actual values (check before phone/number so ISO/slash dates are never misclassified)
    date_hint = sample.map(lambda v: bool(re.search(r"[-/]|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", v, re.I)))
    if float(date_hint.mean()) >= 0.5:
        date_parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if float(date_parsed.notna().mean()) >= 0.5:
            has_time = sample.str.contains(r"\d{1,2}:\d{2}").mean() >= 0.3
            return "Datetime" if has_time else "Date"

    if float(sample.map(lambda v: bool(_PHONE_RE.match(v))).mean()) >= 0.7:
        return "Phone number"
    if float(sample.map(lambda v: bool(_CURRENCY_RE.match(v))).mean()) >= 0.6:
        return "Currency"
    if float(sample.map(lambda v: bool(_PERCENT_RE.match(v))).mean()) >= 0.6:
        return "Percentage"
    if float(sample.map(lambda v: bool(_TIME_ONLY_RE.match(v))).mean()) >= 0.7:
        return "Time"

    # Leading-zero numeric codes (e.g. "00123") must stay Identifier
    if float(sample.map(lambda v: bool(re.match(r"^0\d+$", v))).mean()) >= 0.3:
        return "Identifier"

    # Strong numerical evidence including word-numbers ("thirty", "five") & thousands separators
    parsed_nums = sample.map(parse_flexible_number)
    if float(parsed_nums.notna().mean()) >= 0.6:
        if any(k in col_l for k in ("pct", "percent", "rate", "ctr", "margin")):
            return "Percentage"
        if any(k in col_l for k in ("revenue", "salary", "price", "cost", "amount", "spend", "profit", "expense", "budget")):
            return "Currency"
        non_na_nums = parsed_nums.dropna()
        if not non_na_nums.empty and (non_na_nums % 1 == 0).all():
            return "Integer"
        return "Float"

    nunique = int(non_null.nunique())
    if total_rows > 0 and (nunique <= 30 or (nunique / max(len(non_null), 1)) < 0.35):
        return "Categorical"

    return "String"


def validate_date_series(series: pd.Series) -> dict[str, Any]:
    """Check a date-like series for invalid calendar dates and infer DMY vs MDY from unambiguous records."""
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[~non_null.str.lower().isin(MISSING_MARKERS)]
    if non_null.empty:
        return {"invalid_count": 0, "ambiguous_count": 0, "inferred_format": "NONE", "formats": []}

    dmy_evidence = 0
    mdy_evidence = 0
    raw_ambiguous = 0
    formats_seen: set[str] = set()

    for val in non_null.head(1000):
        if _ISO_DATE_RE.match(val):
            formats_seen.add("ISO")
            continue
        m = _AMBIGUOUS_SLASH_DATE_RE.match(val)
        if m:
            formats_seen.add("SLASH_OR_DASH")
            p1, p2 = int(m.group(1)), int(m.group(2))
            if p1 > 12 and 1 <= p2 <= 12:
                dmy_evidence += 1
            elif p2 > 12 and 1 <= p1 <= 12:
                mdy_evidence += 1
            elif 1 <= p1 <= 12 and 1 <= p2 <= 12 and p1 != p2:
                raw_ambiguous += 1

    if dmy_evidence > 0 and mdy_evidence == 0:
        inferred_format = "DMY"
        ambiguous_count = 0
        parsed = pd.to_datetime(non_null, errors="coerce", dayfirst=True, format="mixed")
    elif mdy_evidence > 0 and dmy_evidence == 0:
        inferred_format = "MDY"
        ambiguous_count = 0
        parsed = pd.to_datetime(non_null, errors="coerce", dayfirst=False, format="mixed")
    elif raw_ambiguous > 0 or (dmy_evidence > 0 and mdy_evidence > 0):
        inferred_format = "AMBIGUOUS"
        ambiguous_count = raw_ambiguous + (min(dmy_evidence, mdy_evidence) if dmy_evidence and mdy_evidence else 0)
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
    else:
        inferred_format = "ISO" if "ISO" in formats_seen else "UNAMBIGUOUS"
        ambiguous_count = 0
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")

    invalid_count = int(parsed.isna().sum())
    return {
        "invalid_count": invalid_count,
        "ambiguous_count": ambiguous_count,
        "inferred_format": inferred_format,
        "dmy_evidence": dmy_evidence,
        "mdy_evidence": mdy_evidence,
        "formats": sorted(formats_seen),
    }


def detect_outliers_multimethod(series: pd.Series) -> dict[str, Any]:
    """Detect statistical outliers using IQR, Z-score, Modified Z-score, and Percentiles."""
    non_null = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    n = len(non_null)
    if n < 4:
        return {"iqr_count": 0, "zscore_count": 0, "modified_zscore_count": 0, "percentile_count": 0, "bounds": None}

    q1, q3 = float(non_null.quantile(0.25)), float(non_null.quantile(0.75))
    iqr = q3 - q1
    iqr_low, iqr_high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    iqr_count = int(((non_null < iqr_low) | (non_null > iqr_high)).sum()) if iqr > 0 else 0

    std = float(non_null.std())
    mean = float(non_null.mean())
    zscore_count = int((np.abs((non_null - mean) / std) > 3.0).sum()) if std > 0 else 0

    med = float(non_null.median())
    mad = float(np.median(np.abs(non_null - med)))
    if mad > 0:
        mod_z = 0.6745 * (non_null - med) / mad
        mod_z_count = int((np.abs(mod_z) > 3.5).sum())
    else:
        mod_z_count = 0

    if n >= 20:
        p01, p99 = float(non_null.quantile(0.01)), float(non_null.quantile(0.99))
        pct_count = int(((non_null < p01) | (non_null > p99)).sum())
    else:
        pct_count = 0

    return {
        "iqr_count": iqr_count,
        "zscore_count": zscore_count,
        "modified_zscore_count": mod_z_count,
        "percentile_count": pct_count,
        "bounds": {"iqr_low": round(iqr_low, 4), "iqr_high": round(iqr_high, 4)},
    }


def detect_duplicates_multilevel(df: pd.DataFrame, pk_candidates: list[str]) -> dict[str, Any]:
    """Detect exact duplicates, duplicate primary-key identifiers (with conflict split), and near-duplicates."""
    if df.empty:
        return {
            "exact_duplicates": 0,
            "duplicate_identifiers": {},
            "pk_conflict_details": {},
            "near_duplicates": 0,
        }

    exact = int(df.duplicated().sum())
    dup_ids: dict[str, int] = {}
    pk_conflict_details: dict[str, dict[str, int]] = {}
    for pk in pk_candidates:
        if pk in df.columns:
            cnt = int(df[pk].dropna().duplicated().sum())
            if cnt > 0:
                dup_ids[pk] = cnt
                # Split into exact duplicate rows vs conflicting rows sharing the same PK
                dup_pk_vals = df.loc[df[pk].dropna().duplicated(keep=False).reindex(df.index, fill_value=False), pk]
                sub = df[df[pk].isin(dup_pk_vals.unique())]
                exact_in_sub = int(sub.duplicated().sum())
                conflicting_rows = max(0, len(sub) - sub[pk].nunique() - exact_in_sub)
                pk_conflict_details[pk] = {
                    "total_duplicate_ids": cnt,
                    "exact_duplicate_rows": exact_in_sub,
                    "conflicting_rows": conflicting_rows,
                }

    # Near-duplicates: normalize text columns (strip + lowercase) and compare beyond exact duplicates
    norm_df = df.copy()
    for col in norm_df.columns:
        if is_text_series(norm_df[col]):
            norm_df[col] = norm_df[col].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    norm_dups = int(norm_df.duplicated().sum())
    near_dups = max(0, norm_dups - exact)

    return {
        "exact_duplicates": exact,
        "duplicate_identifiers": dup_ids,
        "pk_conflict_details": pk_conflict_details,
        "near_duplicates": near_dups,
    }


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    norm_map = {re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_"): str(c) for c in df.columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    return None


def validate_domain_and_cross_column_rules(df: pd.DataFrame, domains: list[str]) -> list[dict[str, Any]]:
    """Run domain-aware and cross-column validation without inventing relationships."""
    if df.empty:
        return []

    issues: list[dict[str, Any]] = []

    # Age sanity
    age_col = _find_col(df, ["age"])
    if age_col:
        ages = pd.to_numeric(df[age_col], errors="coerce")
        bad_age = int(((ages < 0) | (ages > 120)).sum())
        if bad_age > 0:
            issues.append({
                "issue_type": "invalid_value",
                "column": age_col,
                "severity": "critical",
                "count": bad_age,
                "description": f"{bad_age} age value(s) outside [0, 120].",
                "manual_review_required": True,
            })

    # Sales cross-column: unit_price * quantity == total_amount
    price_col = _find_col(df, ["unit_price", "price"])
    qty_col = _find_col(df, ["quantity", "qty", "units_sold", "units"])
    total_col = _find_col(df, ["total_amount", "total", "revenue"])
    if price_col and qty_col:
        p = pd.to_numeric(df[price_col], errors="coerce")
        q = pd.to_numeric(df[qty_col], errors="coerce")
        neg_q = int((q <= 0).sum())
        if neg_q > 0 and "Sales" in domains:
            issues.append({
                "issue_type": "business_rule_violation",
                "column": qty_col,
                "severity": "warning",
                "count": neg_q,
                "description": f"{neg_q} record(s) have zero or negative quantity in `{qty_col}`.",
                "manual_review_required": True,
            })
        if total_col:
            t = pd.to_numeric(df[total_col], errors="coerce")
            expected = p * q
            valid_mask = p.notna() & q.notna() & t.notna()
            mismatch_mask = valid_mask & (np.abs(t - expected) > np.maximum(0.01, np.abs(expected) * 0.02))
            mismatch = int(mismatch_mask.sum())
            if mismatch > 0:
                samples = [
                    {"row_id": str(idx), "expected": round(float(expected.loc[idx]), 2), "actual": float(t.loc[idx]), "explanation": f"{price_col} * {qty_col} != {total_col}"}
                    for idx in df.index[mismatch_mask][:10]
                ]
                issues.append({
                    "issue_type": "cross_column_mismatch",
                    "column": total_col,
                    "severity": "warning",
                    "count": mismatch,
                    "description": f"{mismatch} row(s) where `{price_col} * {qty_col}` differs from `{total_col}` (>2% tolerance).",
                    "discrepancy_samples": samples,
                    "manual_review_required": True,
                })

    # Finance: revenue - expenses == profit
    rev_col = _find_col(df, ["revenue", "income"])
    exp_col = _find_col(df, ["expenses", "expense", "cost"])
    prof_col = _find_col(df, ["profit", "net_profit"])
    if rev_col and exp_col and prof_col:
        r = pd.to_numeric(df[rev_col], errors="coerce")
        e = pd.to_numeric(df[exp_col], errors="coerce")
        pr = pd.to_numeric(df[prof_col], errors="coerce")
        valid = r.notna() & e.notna() & pr.notna()
        expected_p = r - e
        mismatch_mask = valid & (np.abs(expected_p - pr) > np.maximum(0.01, np.abs(r) * 0.02))
        mismatch = int(mismatch_mask.sum())
        if mismatch > 0:
            samples = [
                {"row_id": str(idx), "expected": round(float(expected_p.loc[idx]), 2), "actual": float(pr.loc[idx]), "explanation": f"{rev_col} - {exp_col} != {prof_col}"}
                for idx in df.index[mismatch_mask][:10]
            ]
            issues.append({
                "issue_type": "business_rule_violation",
                "column": prof_col,
                "severity": "critical",
                "count": mismatch,
                "description": f"{mismatch} row(s) where `{rev_col} - {exp_col}` disagrees with `{prof_col}`.",
                "discrepancy_samples": samples,
                "manual_review_required": True,
            })

    # Marketing: clicks <= impressions, conversions <= clicks
    imp_col = _find_col(df, ["impressions", "impression"])
    clk_col = _find_col(df, ["clicks", "click"])
    conv_col = _find_col(df, ["conversions", "conversion"])
    ctr_col = _find_col(df, ["ctr"])
    if imp_col and clk_col:
        imp = pd.to_numeric(df[imp_col], errors="coerce")
        clk = pd.to_numeric(df[clk_col], errors="coerce")
        bad_clk = int((imp.notna() & clk.notna() & (clk > imp)).sum())
        if bad_clk > 0:
            issues.append({
                "issue_type": "business_rule_violation",
                "column": clk_col,
                "severity": "critical",
                "count": bad_clk,
                "description": f"{bad_clk} row(s) where `{clk_col}` exceeds `{imp_col}`.",
                "manual_review_required": True,
            })
    if clk_col and conv_col:
        clk = pd.to_numeric(df[clk_col], errors="coerce")
        conv = pd.to_numeric(df[conv_col], errors="coerce")
        bad_conv = int((clk.notna() & conv.notna() & (conv > clk)).sum())
        if bad_conv > 0:
            issues.append({
                "issue_type": "business_rule_violation",
                "column": conv_col,
                "severity": "warning",
                "count": bad_conv,
                "description": f"{bad_conv} row(s) where `{conv_col}` exceeds `{clk_col}`.",
                "manual_review_required": True,
            })
    if ctr_col:
        ctr = pd.to_numeric(df[ctr_col], errors="coerce")
        bad_ctr = int(((ctr < 0) | (ctr > 100)).sum())
        if bad_ctr > 0:
            issues.append({
                "issue_type": "invalid_value",
                "column": ctr_col,
                "severity": "critical",
                "count": bad_ctr,
                "description": f"{bad_ctr} row(s) with `{ctr_col}` outside [0, 100].",
                "manual_review_required": True,
            })
        if imp_col and clk_col:
            imp = pd.to_numeric(df[imp_col], errors="coerce")
            clk = pd.to_numeric(df[clk_col], errors="coerce")
            valid_ctr = imp.notna() & (imp > 0) & clk.notna() & ctr.notna()
            expected_ctr = (clk / imp.replace(0, np.nan)) * 100.0
            ctr_mismatch_mask = valid_ctr & (np.abs(expected_ctr - ctr) > 0.5)
            ctr_mismatch = int(ctr_mismatch_mask.sum())
            if ctr_mismatch > 0:
                samples = [
                    {"row_id": str(idx), "expected": round(float(expected_ctr.loc[idx]), 2), "actual": float(ctr.loc[idx]), "explanation": f"({clk_col}/{imp_col})*100 != {ctr_col}"}
                    for idx in df.index[ctr_mismatch_mask][:10]
                ]
                issues.append({
                    "issue_type": "cross_column_mismatch",
                    "column": ctr_col,
                    "severity": "warning",
                    "count": ctr_mismatch,
                    "description": f"{ctr_mismatch} row(s) where `{ctr_col}` disagrees with `({clk_col} / {imp_col}) * 100`.",
                    "discrepancy_samples": samples,
                    "manual_review_required": True,
                })

    # HR: negative salary, hire_date <= leave_date
    sal_col = _find_col(df, ["salary", "compensation"])
    if sal_col:
        sal = pd.to_numeric(df[sal_col], errors="coerce")
        neg_sal = int((sal < 0).sum())
        if neg_sal > 0:
            issues.append({
                "issue_type": "invalid_value",
                "column": sal_col,
                "severity": "critical",
                "count": neg_sal,
                "description": f"{neg_sal} negative `{sal_col}` record(s).",
                "manual_review_required": True,
            })
    hire_col = _find_col(df, ["hire_date", "joining_date", "start_date"])
    leave_col = _find_col(df, ["leave_date", "leaving_date", "termination_date", "end_date"])
    if hire_col and leave_col:
        hd = pd.to_datetime(df[hire_col], errors="coerce")
        ld = pd.to_datetime(df[leave_col], errors="coerce")
        bad_seq = int((hd.notna() & ld.notna() & (hd > ld)).sum())
        if bad_seq > 0:
            issues.append({
                "issue_type": "cross_column_mismatch",
                "column": leave_col,
                "severity": "critical",
                "count": bad_seq,
                "description": f"{bad_seq} row(s) where `{hire_col}` is after `{leave_col}`.",
                "manual_review_required": True,
            })

    # Sports: negative score / goals / points + match_result vs team_score/opponent_score
    for sp_cand in ("score", "goals", "points", "runs"):
        sp_col = _find_col(df, [sp_cand])
        if sp_col and "Sports" in domains:
            sp_vals = pd.to_numeric(df[sp_col], errors="coerce")
            neg_sp = int((sp_vals < 0).sum())
            if neg_sp > 0:
                issues.append({
                    "issue_type": "invalid_value",
                    "column": sp_col,
                    "severity": "critical",
                    "count": neg_sp,
                    "description": f"{neg_sp} negative `{sp_col}` value(s) in Sports dataset.",
                    "manual_review_required": True,
                })

    t_score_col = _find_col(df, ["team_score", "home_score", "score"])
    o_score_col = _find_col(df, ["opponent_score", "away_score"])
    res_col = _find_col(df, ["match_result", "result", "outcome"])
    if t_score_col and o_score_col and res_col:
        ts = pd.to_numeric(df[t_score_col], errors="coerce")
        os_ = pd.to_numeric(df[o_score_col], errors="coerce")
        res_l = df[res_col].astype(str).str.strip().str.lower()
        valid_sp = ts.notna() & os_.notna() & df[res_col].notna()
        bad_win = valid_sp & res_l.isin({"win", "w", "won"}) & (ts <= os_)
        bad_loss = valid_sp & res_l.isin({"loss", "l", "lost", "lose"}) & (ts >= os_)
        bad_draw = valid_sp & res_l.isin({"draw", "d", "tie", "tied"}) & (ts != os_)
        bad_sp_mask = bad_win | bad_loss | bad_draw
        bad_sp_cnt = int(bad_sp_mask.sum())
        if bad_sp_cnt > 0:
            samples = [
                {"row_id": str(idx), "expected": ("Win" if ts.loc[idx] > os_.loc[idx] else ("Loss" if ts.loc[idx] < os_.loc[idx] else "Draw")), "actual": str(df.loc[idx, res_col]), "explanation": f"{t_score_col}={ts.loc[idx]} vs {o_score_col}={os_.loc[idx]}"}
                for idx in df.index[bad_sp_mask][:10]
            ]
            issues.append({
                "issue_type": "cross_column_mismatch",
                "column": res_col,
                "severity": "critical",
                "count": bad_sp_cnt,
                "description": f"{bad_sp_cnt} row(s) where `{res_col}` contradicts `{t_score_col}` vs `{o_score_col}`.",
                "discrepancy_samples": samples,
                "manual_review_required": True,
            })

    return issues


def validate_dataset(df: pd.DataFrame, domains: list[str] | None = None) -> dict[str, Any]:
    """Run full dataset validation and compute weighted quality score + check pass rate."""
    if df.empty:
        return {
            "rows": 0,
            "columns": int(df.shape[1]),
            "checks_total": 1,
            "checks_passed": 0,
            "checks_passed_pct": 0.0,
            "quality_score": 0.0,
            "is_100_percent_clean": False,
            "issues": [{"issue_type": "empty_dataset", "column": "__all__", "severity": "critical", "count": 0, "description": "Dataset has 0 rows.", "manual_review_required": True}],
            "critical_issues": 1,
            "duplicate_summary": {"exact_duplicates": 0, "duplicate_identifiers": {}, "near_duplicates": 0},
        }

    dom_info = detect_domains(df)
    active_domains = domains or dom_info["detected_domains"]
    total_rows = int(len(df))
    total_cells = max(total_rows * int(df.shape[1]), 1)

    issues: list[dict[str, Any]] = []
    pk_candidates: list[str] = []
    missing_total = 0
    invalid_dates_total = 0
    ambiguous_dates_total = 0
    inconsistent_text_cols = 0

    for col in df.columns:
        s = df[col]
        sem_type = detect_semantic_type(str(col), s, total_rows)
        if sem_type == "Identifier" and s.dropna().nunique() >= max(2, int(total_rows * 0.5)):
            pk_candidates.append(str(col))

        miss = count_missing_with_markers(s)
        missing_total += miss
        if miss > 0:
            sev = "critical" if sem_type in {"Identifier", "Currency"} else "warning"
            issues.append({
                "issue_type": "missing_values",
                "column": str(col),
                "severity": sev,
                "count": miss,
                "description": f"{miss} missing value(s) (including markers) in `{col}`.",
                "manual_review_required": sem_type == "Identifier",
            })

        if sem_type in {"Date", "Datetime"} and not pd.api.types.is_datetime64_any_dtype(s):
            dv = validate_date_series(s)
            invalid_dates_total += dv["invalid_count"]
            ambiguous_dates_total += dv["ambiguous_count"]
            if dv["invalid_count"] > 0:
                issues.append({
                    "issue_type": "invalid_date",
                    "column": str(col),
                    "severity": "critical",
                    "count": dv["invalid_count"],
                    "description": f"{dv['invalid_count']} invalid date(s) in `{col}`.",
                    "manual_review_required": True,
                })
            if dv["ambiguous_count"] > 0:
                issues.append({
                    "issue_type": "ambiguous_date",
                    "column": str(col),
                    "severity": "warning",
                    "count": dv["ambiguous_count"],
                    "description": f"{dv['ambiguous_count']} ambiguous DD/MM vs MM/DD date(s) in `{col}`.",
                    "manual_review_required": True,
                })

        if is_text_series(s) and sem_type in {"Categorical", "String", "Geographic information"}:
            non_null = s.dropna().astype(str)
            ws_cnt = int((non_null != non_null.str.strip()).sum())
            if ws_cnt > 0:
                inconsistent_text_cols += 1
                issues.append({
                    "issue_type": "inconsistent_text",
                    "column": str(col),
                    "severity": "info",
                    "count": ws_cnt,
                    "description": f"{ws_cnt} value(s) with leading/trailing whitespace in `{col}`.",
                    "manual_review_required": False,
                })

    dup_summary = detect_duplicates_multilevel(df, pk_candidates)
    if dup_summary["exact_duplicates"] > 0:
        issues.append({
            "issue_type": "exact_duplicates",
            "column": "__all__",
            "severity": "warning",
            "count": dup_summary["exact_duplicates"],
            "description": f"{dup_summary['exact_duplicates']} exact duplicate row(s).",
            "manual_review_required": False,
        })
    for pk_col, cnt in dup_summary["duplicate_identifiers"].items():
        issues.append({
            "issue_type": "duplicate_identifier",
            "column": pk_col,
            "severity": "critical",
            "count": cnt,
            "description": f"{cnt} duplicate identifier(s) in `{pk_col}`.",
            "manual_review_required": True,
        })

    rule_issues = validate_domain_and_cross_column_rules(df, active_domains)
    issues.extend(rule_issues)

    # Validation check accounting (6 core validation dimensions)
    checks = {
        "completeness": missing_total == 0,
        "exact_uniqueness": dup_summary["exact_duplicates"] == 0,
        "identifier_uniqueness": len(dup_summary["duplicate_identifiers"]) == 0,
        "date_validity": invalid_dates_total == 0 and ambiguous_dates_total == 0,
        "text_consistency": inconsistent_text_cols == 0,
        "business_rules": len(rule_issues) == 0,
    }
    checks_total = len(checks)
    checks_passed = sum(1 for v in checks.values() if v)
    checks_passed_pct = round((checks_passed / checks_total) * 100, 1)

    missing_pct = (missing_total / total_cells) * 100.0
    dup_pct = (dup_summary["exact_duplicates"] / max(total_rows, 1)) * 100.0
    invalid_pct = ((invalid_dates_total + sum(i["count"] for i in rule_issues)) / max(total_rows, 1)) * 100.0

    quality_score = round(
        max(
            0.0,
            100.0
            - min(35.0, missing_pct * 1.2)
            - min(20.0, dup_pct * 1.0)
            - min(25.0, invalid_pct * 0.8)
            - min(10.0, inconsistent_text_cols * 2.5)
            - min(10.0, len(dup_summary["duplicate_identifiers"]) * 5.0),
        ),
        1,
    )
    critical_count = sum(1 for i in issues if i["severity"] == "critical")
    is_clean = (checks_passed == checks_total) and (critical_count == 0)

    return {
        "rows": total_rows,
        "columns": int(df.shape[1]),
        "checks_total": checks_total,
        "checks_passed": checks_passed,
        "checks_passed_pct": checks_passed_pct,
        "quality_score": quality_score,
        "is_100_percent_clean": is_clean,
        "issues": issues,
        "critical_issues": critical_count,
        "duplicate_summary": dup_summary,
        "missing_total": missing_total,
        "invalid_dates_total": invalid_dates_total,
        "ambiguous_dates_total": ambiguous_dates_total,
    }
