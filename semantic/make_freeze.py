"""Write SHA-256 pins for the delivered semantic files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = {}
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.name != "freeze.json":
            files[path.name] = digest(path)
    target = HERE / "freeze.json"
    target.write_text(json.dumps(files, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print(json.dumps({"files": len(files), "freeze": str(target)}))


if __name__ == "__main__":
    main()
