"""Runtime configuration, loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_FIXTURES_DIR = PACKAGE_DIR / "data" / "fixtures"


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)) or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """All tunables in one place so they are easy to explain and test."""

    jobs_provider: str = "fixture"
    adzuna_app_id: str | None = None
    adzuna_app_key: str | None = None
    adzuna_country: str = "us"

    llm_provider: str = "none"
    llm_model: str = "gpt-4o-mini"
    llm_fallback_model: str | None = None
    llm_base_url: str | None = None
    llm_temperature: float = 0.0

    target_postings: int = 40
    min_postings: int = 8
    max_broaden_attempts: int = 2
    batch_size: int = 40
    max_postings_considered: int = 200
    enable_plan_approval: bool = False
    report_currency: str | None = None

    fixtures_dir: Path = field(default=DEFAULT_FIXTURES_DIR)

    @property
    def llm_enabled(self) -> bool:
        if self.llm_provider in {"", "none", "off"}:
            return False
        if not self.llm_provider:
            return False
        return bool(os.getenv("OPENAI_API_KEY") or self.llm_base_url)

    @property
    def adzuna_enabled(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)

    def with_overrides(self, **kwargs) -> Settings:
        return replace(self, **kwargs)


def load_settings(**overrides) -> Settings:
    """Build Settings from the environment, then apply explicit overrides."""

    provider = _env("JOBS_PROVIDER")
    app_id = _env("ADZUNA_APP_ID")
    app_key = _env("ADZUNA_APP_KEY")
    if provider is None:
        provider = "adzuna" if (app_id and app_key) else "fixture"

    llm_provider = _env("LLM_PROVIDER", "openai")
    if llm_provider is None:
        llm_provider = "none"
    if (
        llm_provider.lower() == "openai"
        and not os.getenv("OPENAI_API_KEY")
        and not _env("LLM_BASE_URL")
    ):
        llm_provider = "none"

    settings = Settings(
        jobs_provider=provider.lower(),
        adzuna_app_id=app_id,
        adzuna_app_key=app_key,
        adzuna_country=(_env("ADZUNA_COUNTRY", "us") or "us").lower(),
        llm_provider=llm_provider.lower(),
        llm_model=_env("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
        llm_fallback_model=_env("LLM_FALLBACK_MODEL"),
        llm_base_url=_env("LLM_BASE_URL"),
        llm_temperature=float(_env("LLM_TEMPERATURE", "0") or 0),
        target_postings=_env_int("TARGET_POSTINGS", 40),
        min_postings=_env_int("MIN_POSTINGS", 8),
        max_broaden_attempts=_env_int("MAX_BROADEN_ATTEMPTS", 2),
        batch_size=_env_int("BATCH_SIZE", 40),
        max_postings_considered=_env_int("MAX_POSTINGS_CONSIDERED", 200),
        enable_plan_approval=_env_bool("ENABLE_PLAN_APPROVAL", False),
        report_currency=(_env("REPORT_CURRENCY") or "").upper() or None,
        fixtures_dir=Path(
            _env("FIXTURES_DIR", str(DEFAULT_FIXTURES_DIR)) or DEFAULT_FIXTURES_DIR
        ),
    )
    filtered = {
        k: v for k, v in overrides.items() if v is not None and hasattr(settings, k)
    }
    return settings.with_overrides(**filtered) if filtered else settings
