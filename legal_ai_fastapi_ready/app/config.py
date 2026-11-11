import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]


def integer(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name, str(default))
    value = int(raw)
    if not low <= value <= high:
        raise ValueError(f'{name} must be in [{low}, {high}]')
    return value


@dataclass(frozen=True)
class Settings:
    kb_dir: Path
    catalog_db: Path
    ml_base_url: str
    ml_api_key: str
    allowed_origins: tuple[str, ...]
    allowed_hosts: tuple[str, ...]
    max_body_bytes: int
    max_concurrent_ai: int
    ai_timeout_seconds: int
    rate_per_minute: int
    trust_proxy: bool
    readiness_needs_ml: bool

    @classmethod
    def load(cls):
        ml_base_url = os.getenv('ML_BASE_URL', 'http://ai:8001').rstrip('/')
        parsed = urlparse(ml_base_url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('ML_BASE_URL must be an http(s) origin without userinfo/query/fragment')
        return cls(
            kb_dir=Path(os.getenv('KB_DIR', str(ROOT / 'knowledge-base'))).resolve(),
            catalog_db=Path(os.getenv('CATALOG_DB', str(ROOT / 'data' / 'catalog.sqlite3'))).resolve(),
            ml_base_url=ml_base_url,
            ml_api_key=os.getenv('ML_API_KEY', ''),
            allowed_origins=tuple(filter(None, (s.strip() for s in os.getenv('ALLOWED_ORIGINS', 'http://localhost:5173,http://127.0.0.1:5173').split(',')))),
            allowed_hosts=tuple(filter(None, (s.strip() for s in os.getenv('ALLOWED_HOSTS', 'localhost,127.0.0.1,backend,api,testserver').split(',')))),
            max_body_bytes=integer('MAX_BODY_BYTES', 32768, 2048, 1048576),
            max_concurrent_ai=integer('MAX_CONCURRENT_AI', 5, 1, 128),
            ai_timeout_seconds=integer('AI_TIMEOUT_SECONDS', 75, 5, 300),
            rate_per_minute=integer('RATE_PER_MINUTE', 20, 1, 10000),
            trust_proxy=os.getenv('TRUST_PROXY', 'false').lower() == 'true',
            readiness_needs_ml=os.getenv('READINESS_NEEDS_ML', 'false').lower() == 'true',
        )
