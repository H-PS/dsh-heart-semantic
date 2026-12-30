"""Rebuild the frozen one-hop weights from train only. Print JSON to stdout."""
from hashlib import sha256
import json
from pathlib import Path

from scripts import study_origin56 as study
from s90_lanes.eval.dataset import read_rows

REFERENCE = Path(__file__).resolve().parents[1] / "reports/s90-final/v3/STUDY56-dev.json"
REFERENCE_SHA256 = "3f3dc9b14b21efd74e5fe459d28314bad0413248a6c647eb2e0b3b0f2c76620c"


def train():
    raw = REFERENCE.read_bytes()
    if sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("changed study reference")
    expected = json.loads(raw)
    if sha256(Path(study.__file__).read_bytes()).hexdigest() != expected["script"]:
        raise ValueError("changed training script")
    rows = read_rows("train")
    digest = study.origin.old.audit.digest
    if digest(rows) != expected["train"]:
        raise ValueError("unexpected training data")
    samples = study.origin.prior.fit_rows(rows)["active"]
    weights = study.origin.prior.fit_slots(samples, "root")
    stems = study.learn(rows)
    if (digest(weights) != expected["model"] or stems != expected["stems"]
            or digest(rows) != expected["train"]):
        raise ValueError("training drift")
    return dict(weights=weights, stems=sorted(stems), train_sha256=expected["train"])


if __name__ == "__main__":
    print(json.dumps(train(), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False))
