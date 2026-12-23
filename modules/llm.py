"""Unified LLM client, retry logic, JSON schema validation, and PII-safe context builders."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, TypeVar

import pandas as pd
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

_PII_COL_PATTERN = re.compile(
    r"(?:(?:^|_)(?:name|first_name|last_name|full_name|email|e_mail|mail|phone|mobile|tel|ssn|passport|address|street|zip|postal|id)(?:$|_))",
    re.IGNORECASE,
)
_EMAIL_VALUE_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_VALUE_PATTERN = re.compile(r"(?:\+?\d[\d\-\s().]{6,}\d)")


class LLMError(RuntimeError):
    """Raised when an LLM call fails after retries or is misconfigured."""


class LLMValidationError(LLMError):
    """Raised when LLM output fails JSON parsing or Pydantic schema validation."""


def _resolve_api_config() -> tuple[str | None, str | None, str]:
    """Resolve API key, base URL, and model name from environment variables."""
    groq_key = os.getenv("GROQ_API_KEY")
    xai_key = os.getenv("XAI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    api_key = xai_key or groq_key or openai_key
    base_url = os.getenv("LLM_BASE_URL")
    if not base_url:
        if xai_key or groq_key:
            base_url = "https://api.groq.com/openai/v1"
        else:
            base_url = "https://api.openai.com/v1"

    model = os.getenv("AI_ANALYST_MODEL", "openai/gpt-oss-120b")
    return api_key, base_url, model


def is_llm_available() -> bool:
    """Return True if an LLM API key is configured."""
    api_key, _, _ = _resolve_api_config()
    return bool(api_key and api_key.strip())


class LLMClient:
    """OpenAI-compatible LLM client with exponential backoff retries and schema validation."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        env_key, env_url, env_model = _resolve_api_config()
        self.api_key = api_key if api_key is not None else env_key
        self.base_url = base_url if base_url is not None else env_url
        self.model = model if model is not None else env_model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._client = (
            OpenAI(api_key=self.api_key, base_url=self.base_url)
            if self.api_key
            else None
        )

    def call_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str:
        """Send a prompt to the LLM with retries and return plain text."""
        if self._client is None:
            raise LLMError(
                "No LLM API key configured. Set GROQ_API_KEY, XAI_API_KEY, or OPENAI_API_KEY in .env."
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resolved_max_tokens = max_tokens if max_tokens is not None else int(os.getenv("LLM_MAX_TOKENS", "900"))

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=resolved_max_tokens,
                )
                content = response.choices[0].message.content
                return content or ""
            except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code < 500 and exc.status_code != 429:
                    raise LLMError(f"LLM API error ({exc.status_code}): {exc.message}") from exc
                last_exc = exc
            except Exception as exc:
                raise LLMError(f"Unexpected LLM error: {exc}") from exc

            if attempt < self.max_retries:
                time.sleep(self.retry_delay * (2 ** (attempt - 1)))

        raise LLMError(
            f"LLM request failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def call_json(
        self,
        prompt: str,
        schema_model: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> T:
        """Send a prompt expecting JSON and validate it against a Pydantic model."""
        schema_hint = json.dumps(schema_model.model_json_schema(), indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            "Return ONLY valid JSON matching this JSON schema (no markdown fences, no commentary):\n"
            f"{schema_hint}"
        )
        raw = self.call_text(full_prompt, system_prompt=system_prompt, temperature=temperature)
        cleaned = _strip_json_fences(raw)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMValidationError(f"LLM returned invalid JSON: {exc}") from exc

        try:
            return schema_model.model_validate(payload)
        except ValidationError as exc:
            raise LLMValidationError(f"LLM JSON failed schema validation: {exc}") from exc


def _strip_json_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def get_llm_client() -> LLMClient:
    """Create a default LLMClient from environment configuration."""
    return LLMClient()


def _is_pii_column(col_name: str) -> bool:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(col_name).strip()).strip("_")
    return bool(_PII_COL_PATTERN.search(normalized))


def _mask_value(val: Any, col_is_pii: bool) -> Any:
    if pd.isna(val):
        return val
    text = str(val)
    if col_is_pii:
        if "@" in text:
            return "***@***.***"
        return "[MASKED]"
    text = _EMAIL_VALUE_PATTERN.sub("***@***.***", text)
    text = _PHONE_VALUE_PATTERN.sub("[PHONE]", text)
    return text


def mask_pii_dataframe(df: pd.DataFrame, max_rows: int = 10) -> pd.DataFrame:
    """Return a small sample DataFrame with PII columns and inline email/phone patterns masked."""
    sample = df.head(max_rows).copy()
    for col in sample.columns:
        col_pii = _is_pii_column(col)
        if col_pii or pd.api.types.is_string_dtype(sample[col]) or pd.api.types.is_object_dtype(sample[col]):
            sample[col] = sample[col].map(lambda v, p=col_pii: _mask_value(v, p))
    return sample


def build_full_dataset_summary(df: pd.DataFrame, sample_rows: int = 10) -> dict[str, Any]:
    """Compute full-dataset schema and aggregates in Python plus a small PII-masked sample."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical_cols = [
        col for col in df.columns if col not in numeric_cols and col not in datetime_cols
    ]

    column_summaries: dict[str, Any] = {}
    total_rows = int(len(df))

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_pct": round((missing_count / total_rows) * 100, 2) if total_rows else 0.0,
            "unique_count": int(series.nunique(dropna=True)),
        }

        if col in numeric_cols:
            non_null = series.dropna()
            if not non_null.empty:
                info["stats"] = {
                    "min": float(non_null.min()),
                    "max": float(non_null.max()),
                    "mean": round(float(non_null.mean()), 4),
                    "median": float(non_null.median()),
                    "std": round(float(non_null.std()), 4) if len(non_null) > 1 else 0.0,
                    "sum": round(float(non_null.sum()), 4),
                }
        elif col in datetime_cols:
            non_null = series.dropna()
            if not non_null.empty:
                info["date_range"] = {
                    "min": str(non_null.min()),
                    "max": str(non_null.max()),
                    "span_days": int((non_null.max() - non_null.min()).days),
                }
        else:
            if _is_pii_column(col):
                info["top_values"] = "[MASKED_PII_COLUMN]"
            else:
                vc = series.dropna().astype(str).value_counts().head(10)
                info["top_values"] = {str(k): int(v) for k, v in vc.items()}

        column_summaries[str(col)] = info

    masked_sample = mask_pii_dataframe(df, max_rows=sample_rows)

    return {
        "rows": total_rows,
        "columns": [str(c) for c in df.columns],
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_columns": [str(c) for c in categorical_cols],
        "datetime_columns": [str(c) for c in datetime_cols],
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_aggregates": column_summaries,
        "masked_sample_rows": masked_sample.to_dict(orient="records"),
    }
