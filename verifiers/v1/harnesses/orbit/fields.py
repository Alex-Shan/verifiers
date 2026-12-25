"""Lightweight lexical audit of public tabular inputs, advisory only."""

import csv
import json
import re
from pathlib import Path


def input_fields(data):
    fields = []
    if data.is_symlink() or not data.is_dir():
        return fields
    for path in sorted(data.iterdir())[:128]:
        if path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8-sig") as f:
                if path.suffix.lower() == ".csv":
                    header = next(csv.reader([f.readline(65536)]), [])
                elif path.suffix.lower() == ".json" and path.stat().st_size < 262144:
                    obj = json.load(f)
                    header = list(obj) if isinstance(obj, dict) else []
                else:
                    continue
        except (ValueError, OSError, csv.Error, RecursionError):
            continue
        for key in header[:128]:
            if re.fullmatch(r"[A-Za-z][\w.-]{1,55}", key):
                fields.append((path.name, key))
    return fields


class FieldAudit:
    def __init__(self, data=Path("/app/data")):
        self.data = data
        self.fields = None
        self.seen = {}

    def report(self, root, changed):
        reports = []
        for name in changed:
            if not (name.startswith("solve") and name.endswith(".py")):
                continue
            path = root / name
            if path.is_symlink() or not path.is_file():
                continue
            if self.fields is None:
                self.fields = input_fields(self.data)
            if not self.fields:
                continue
            with path.open(encoding="utf-8", errors="replace") as f:
                code = f.read(524288).lower()
            words = set(re.findall(r"[\w]+", code))
            missing = [
                (file, key)
                for file, key in self.fields
                if key.lower() not in words
                and (key.isidentifier() or key.lower() not in code)
            ]
            signature = tuple(missing)
            if self.seen.get(name) == signature:
                continue
            self.seen[name] = signature
            missing.sort(
                key=lambda x: (
                    not re.search(
                        r"cap|cost|price|limit|rate|penalty|min|max|time|weight|demand|allow|require|target|duration|_id$",
                        x[1],
                        re.I,
                    )
                )
            )
            by_file = {}
            for file, key in missing[:18]:
                by_file.setdefault(file, []).append(key)
            reports.append(
                f"[Fields] absent={len(missing)} total={len(self.fields)} in {name}. "
                "Check relevant omissions, index joins and units. Indirect access or unused metadata may be valid. "
                + json.dumps(by_file, ensure_ascii=True)[:800]
            )
        return "\n".join(reports)[:1300]
