"""Checkpoint versus random initialization using GCD shared CAM services."""
from experiments.src.runtime_cache import configure_runtime_cache

configure_runtime_cache()
from experiments.src.cam_sanity_job import main

if __name__ == "__main__":
    main()
