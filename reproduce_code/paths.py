from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
SUBMISSION_DIR = PKG_DIR.parent
REPO_ROOT = SUBMISSION_DIR.parent

OUTPUT_DIR = PKG_DIR / "output"
STRAVL_CSV = REPO_ROOT / "dataset" / "Stravl_Travel_Preference_Data.csv"
PUBLIC_DATA = REPO_ROOT / "dataset" / "public"

# published run used the shared experiment cache under the repo root
LEGACY_CACHE = REPO_ROOT / "paper_experiments" / "rec_data_cache_v2.pkl"
