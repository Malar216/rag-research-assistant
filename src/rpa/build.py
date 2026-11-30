"""`rpa build-all`: every offline stage in order. Each stage skips work that is already done
(same settings, same ids), so a rerun after an interruption continues where it stopped."""

import logging
import time

logger = logging.getLogger(__name__)


def build_steps() -> list[tuple[str, callable]]:
    """(name, fn(cfg)) for every offline stage, in dependency order."""
    from rpa.chunk import run_chunking
    from rpa.generate_queries import run_queries
    from rpa.index import run_ingest
    from rpa.load_data import build_corpus
    from rpa.train import mine_hard_negatives, run_training

    return [
        ("load-data", build_corpus),  # skips if the corpus is current
        ("chunk", run_chunking),  # skips unchanged variants
        ("generate-queries", lambda cfg: run_queries(cfg, dry_run=False)),  # resumable by id
        ("mine-negatives", mine_hard_negatives),  # resumable by pair_id
        ("train", run_training),  # skips if best matches config
        ("ingest", run_ingest),  # skips rows already indexed
    ]


def build_all(cfg: dict, only: list[str] | None = None) -> dict:
    """Run the offline stages in order (or only those named). Returns {stage: seconds}."""
    timings = {}
    for name, step in build_steps():
        if only and name not in only:
            continue
        logger.info("build-all: %s ...", name)
        start = time.perf_counter()
        step(cfg)
        timings[name] = round(time.perf_counter() - start, 1)
        logger.info("build-all: %s done in %.0fs", name, timings[name])
    return timings
