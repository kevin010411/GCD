"""Keep the CLI's YAPF grammar cache inside the writable project workspace."""
from pathlib import Path


def configure_runtime_cache():
    import platformdirs
    cache = Path(__file__).resolve().parents[2] / 'output' / 'test_runtime_cache'
    cache.mkdir(parents=True, exist_ok=True)
    platformdirs.user_cache_dir = lambda *args, **kwargs: str(cache)
