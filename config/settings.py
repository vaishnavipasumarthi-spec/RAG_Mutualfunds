"""Configuration settings for the Mutual Fund Facts-Only RAG project."""

from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_SCHEMES_DIR = PROCESSED_DATA_DIR / "schemes"
SOURCES_YAML_PATH = CONFIG_DIR / "sources.yaml"


class SchemeSourceConfig(BaseModel):
    """Single scheme entry from config/sources.yaml."""

    scheme_id: str
    scheme_name: str
    amc_name: str
    amfi_scheme_code: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    url: str


class GeneralSourceConfig(BaseModel):
    """Official procedural or educational source entry."""

    doc_id: str
    topic: str
    title: str
    url: str


class SourcesRegistry(BaseModel):
    """Top-level allowlist and source registry."""

    allowed_domains: List[str]
    schemes: List[SchemeSourceConfig]
    general_sources: List[GeneralSourceConfig] = Field(default_factory=list)


class AppSettings(BaseModel):
    """Runtime settings for Phase 1 ingestion."""

    request_timeout_seconds: float = 20.0
    request_delay_seconds: float = 1.5
    max_retries: int = 2
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )


def load_sources_registry(path: Path = SOURCES_YAML_PATH) -> SourcesRegistry:
    """Load and validate the allowlisted sources registry from YAML."""
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return SourcesRegistry(**raw)


def ensure_data_dirs() -> None:
    """Create local data directories if they do not exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_SCHEMES_DIR.mkdir(parents=True, exist_ok=True)
