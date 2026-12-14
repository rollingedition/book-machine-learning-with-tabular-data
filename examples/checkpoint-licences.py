"""Show the pinned TabICLv2 checkpoint, the recorded run's seconds and threads, and each named checkpoint not run.

The licence, revision and size come from `examples/models.toml`; the seconds, threads and CPU come from the recording's
manifest. Nothing is fitted here: these are the decisions the book made before any score was measured, and the licence
decides which checkpoint runs at all.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before the libraries load)

from lib import report
from lib.context import NAMED_CHECKPOINTS, TABICL_FILE, TABICL_REPO, pinned_model, recorded_manifest

entry = pinned_model(TABICL_REPO)
checkpoint = entry["files"][TABICL_FILE]
manifest = recorded_manifest()

report.show("pinned repository", TABICL_REPO)
report.show("licence", entry["licence"])
report.show("revision", entry["revision"])
report.show("checkpoint file", f"{TABICL_FILE}, {report.count(checkpoint['size'])} bytes")
report.show("recorded run: seconds", f"{manifest['seconds']:.1f}")
report.show("recorded run: threads", str(manifest["threads"]))
report.show("recorded run: context and query calls",
            f"{report.count(manifest['context_rows'])} and {report.count(manifest['query_rows'])}")
report.show("recorded run: CPU", manifest["cpu_model"])
# Same three facts again, with labels that have no colon, so the prose can bind each one to its line.
report.show("recording seconds", f"{manifest['seconds']:.1f}")
report.show("recording threads", str(manifest["threads"]))
report.show("recording CPU", manifest["cpu_model"])
for name in sorted(NAMED_CHECKPOINTS):
    item = NAMED_CHECKPOINTS[name]
    report.show(f"named, not run: {name}", f"{item['licence']} ({item['repo']}); {item['reason']}")
