# Shared project paths and settings.

import os
from pathlib import Path

# Editable installs use the checkout. Wheel installs write relative to the caller.
_SOURCE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = _SOURCE_DIR.parent if _SOURCE_DIR.name == "src" else Path.cwd()
DATA_DIR = Path(os.environ.get("SAMOVAR_DATA_DIR") or PROJECT_ROOT / "data").expanduser()
OUTPUT_DIR = Path(os.environ.get("SAMOVAR_OUTPUT_DIR") or PROJECT_ROOT / "output").expanduser()
RUNS_DIR   = OUTPUT_DIR / "runs"
CACHE_DIR  = OUTPUT_DIR / "cache"
CONFIGS_DIR = PROJECT_ROOT / "configs"

INFECTION_FILE = DATA_DIR / "covid_infected_date_anonymized_h3_10.zip"

CHUNK_SIZE = 50_000


def contact_files() -> list[Path]:
    """Discover archives when loading data, including any added since import."""
    return sorted(DATA_DIR.glob("part-*_contact_h3_10.zip"))
