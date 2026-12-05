"""Restore research downloads, checking each file against its recorded checksum."""

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    manifest = json.loads((ROOT / "data/download_manifest.json").read_text())
    for entry in manifest["files"]:
        path = (ROOT / entry["path"]).resolve()
        if not path.is_relative_to(ROOT / "data/raw"):
            raise ValueError("Download path must be inside data/raw")
        if path.exists():
            content = path.read_bytes()
        else:
            with urllib.request.urlopen(entry["url"], timeout=60) as response:
                content = response.read()
        if (
            len(content) != entry["bytes"]
            or hashlib.sha256(content).hexdigest() != entry["sha256"]
        ):
            raise ValueError(
                f"Source content changed or local file is corrupt: {entry['path']}"
            )
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"Verified {entry['path']}")

    archive = ROOT / "data/raw/misata_preview/preview.zip"
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = (archive.parent / member.filename).resolve()
            if not target.is_relative_to(archive.parent):
                raise ValueError("Archive member escapes the output directory")
        bundle.extractall(archive.parent)


if __name__ == "__main__":
    main()
