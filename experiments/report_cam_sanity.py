"""Summarize saved CAM sanity experiment artifacts."""
from experiments.src.runtime_cache import configure_runtime_cache

configure_runtime_cache()
from pathlib import Path
import sys
from experiments.src.cam_sanity_report import summarize

if __name__ == '__main__':
    summarize(Path(sys.argv[1] if len(sys.argv) > 1 else 'output/cam_sanity_20261007_v2'))
