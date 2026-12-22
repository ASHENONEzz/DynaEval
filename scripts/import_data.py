"""Install verified benchmark files from a local supplementary ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def normalize_metadata(raw):
    fields = ("seq", "db_id", "source_dataset", "source_split", "source_index", "source_key")
    rows = (json.loads(line) for line in raw.splitlines())
    return "".join(json.dumps({k: row[k] for k in fields}) + "\n" for row in rows).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    pending = {}
    with ZipFile(args.archive) as archive:
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if not name.startswith("data/"):
                continue
            matches = [p for p in archive.namelist() if p == name or p.endswith("/" + name)]
            if len(matches) != 1:
                parser.error(f"Expected one copy of {name}, found {len(matches)}")
            with archive.open(matches[0]) as source:
                raw = source.read(32 * 1024 * 1024)
            if name.endswith(".database_metadata.jsonl"):
                raw = normalize_metadata(raw)
            if hashlib.sha256(raw).hexdigest() != digest:
                parser.error(f"Unexpected content for {name}. Check the dataset version.")
            target = ROOT / name
            if target.exists():
                if target.read_bytes() != raw:
                    parser.error(f"Local file differs, refusing to overwrite {name}")
            else:
                pending[target] = raw
    for target, raw in pending.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(raw)
    print(f"Verified benchmark files. Installed {len(pending)} new files.")


if __name__ == "__main__":
    main()
