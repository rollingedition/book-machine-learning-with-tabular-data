"""Record TabICLv2's predictions for chapter 10's comparison, with the pinned checkpoint, on this machine's CPU.

The checkpoint is the one `examples/models.toml` pins, read from the offline cache. The context is `CONTEXT_ROWS`
development calls, drawn with the book's seed and sorted; the queries are the first `QUERY_ROWS` later calls in file
order. The run writes `predictions.csv` (the file row and the probability of each query) and `manifest.json` into the
scratch folder, and both are copied into examples/data/recorded/tabicl-predictions/ only when the run finishes.

Run from the book's folder with the pinned environment:
    RE_SCRATCH=<a scratch folder> HF_HOME=<the offline cache> HF_HUB_OFFLINE=1 <pinned python> recordings/tabicl-predictions.py
"""
import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # recorded.py
sys.path.insert(0, str(HERE.parent / "examples"))  # the lib package

from lib import settings  # first: thread limits and warnings apply before the libraries below load

import numpy as np
from recorded import Recording

from lib.context import CONTEXT_ROWS, QUERY_ROWS, context_positions, ordinal_frame, pinned_model, tabicl_checkpoint
from lib.context import TABICL_REPO
from lib.data import development_mask, load_calls
from lib.splits import later_rows

CLAIM = "tabicl-same-rows"  # the final-claim example that scores these predictions


def cpu_model():
    """Return the CPU's model name from the operating system, for the manifest."""
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def main():
    from tabicl import TabICLClassifier

    df = load_calls()
    assert (df.index.to_numpy() == np.arange(len(df))).all(), "rows must be in file order with a plain index"
    revision = pinned_model(TABICL_REPO)["revision"]
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    recording = Recording("tabicl-predictions", model=TABICL_REPO, model_version=revision,
                          prompt_sha256=script_sha, context_rows=CONTEXT_ROWS, query_rows=QUERY_ROWS,
                          threads=settings.THREADS, random_state=settings.SEED, cpu_model=cpu_model(),
                          context_draw="without replacement from the development calls, drawn with the book's seed "
                                       "and sorted",
                          query_rule="the first later calls in file order")
    with recording as out:
        started = time.perf_counter()
        settings.limit_torch()
        context_rows = context_positions(np.flatnonzero(development_mask(df)), CONTEXT_ROWS)
        query = later_rows(df, CLAIM).iloc[:QUERY_ROWS]
        query_rows = query.index.to_numpy()
        frame = ordinal_frame(df)
        model = TabICLClassifier(model_path=tabicl_checkpoint(), **settings.TABICL)
        model.fit(frame.iloc[context_rows].to_numpy(), df["subscribed"].to_numpy()[context_rows])
        probability = model.predict_proba(frame.iloc[query_rows].to_numpy())[:, 1]
        lines = ["row,probability"] + [f"{int(row)},{float(value)!r}" for row, value in zip(query_rows, probability)]
        (out / "predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        recording.manifest["seconds"] = round(time.perf_counter() - started, 1)


if __name__ == "__main__":
    main()
