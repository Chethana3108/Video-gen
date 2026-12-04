from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
_ENV_FILE = BASE_DIR / ".env"
if _ENV_FILE.exists():
    load_dotenv(dotenv_path=_ENV_FILE, override=False)

STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
AUDIO_DIR = STORAGE_DIR / "audio"
PROCESSED_DIR = STORAGE_DIR / "processed"
EXPORTS_DIR = STORAGE_DIR / "exports"
SAMPLES_DIR = STORAGE_DIR / "samples"

for d in (UPLOAD_DIR, AUDIO_DIR, PROCESSED_DIR, EXPORTS_DIR, SAMPLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

BRIA_API_KEY = os.environ.get("BRIA_API_KEY", "")
BRIA_API_BASE = os.environ.get("BRIA_API_BASE", "https://engine.prod.bria-api.com/v2")

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-omni-1.2-flash")

OPENVERSE_USER_AGENT = "VideoGenStudio/1.0"
