"""Public batch benchmark entrypoint; implementation lives in experiments.src."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main(argv=None):
    from experiments.src.runtime_cache import configure_runtime_cache
    configure_runtime_cache()
    from experiments.src.benchmark_runner import main as benchmark_main
    benchmark_main(argv)

if __name__ == "__main__":
    main()
