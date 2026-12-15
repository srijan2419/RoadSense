"""Restore the pinned demo files for a source checkout using only Python's standard library."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/srijan2419/RoadSense/releases/download/v1.0.0/RoadSense-demo.zip"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(root, archive=None):
    root = root.resolve()
    manifest = (root / "docs/demo-files.sha256").read_text(encoding="ascii")
    pending = {}
    conflicts = []
    for line in manifest.splitlines():
        expected, name = line.split("  ", 1)
        relative = PurePosixPath(name)
        dest = root / name
        if (
            not relative.parts
            or relative.parts[0] not in {"data", "models", "output"}
            or ".." in relative.parts
            or "\\" in name
            or ":" in name
            or dest.resolve() != dest
        ):
            raise ValueError(f"Unexpected path in manifest: {name}")
        if dest.exists():
            if not dest.is_file() or digest(dest) != expected:
                conflicts.append(name)
        else:
            pending[name] = expected
    if conflicts:
        raise ValueError(
            "Existing files differ from v1.0.0. Use a clean clone to keep local work intact.\n"
            + "\n".join(conflicts)
        )
    if not pending:
        print("All demo files verified.")
        return
    with tempfile.TemporaryDirectory(dir=root) as folder:
        temporary = Path(folder)
        if archive is None:
            print("Downloading the RoadSense demo from GitHub...", flush=True)
            archive = temporary / "release.zip"
            with urllib.request.urlopen(URL, timeout=120) as source, archive.open("wb") as target:
                shutil.copyfileobj(source, target, 1024**2)
        with zipfile.ZipFile(archive) as bundle:
            for name, expected in pending.items():
                entry = bundle.getinfo("RoadSense/" + name)
                if entry.file_size > 128 * 1024**2:
                    raise ValueError(f"Unexpected file size: {name}")
                staged = temporary / name
                staged.parent.mkdir(exist_ok=True, parents=True)
                with bundle.open(entry) as source, staged.open("xb") as target:
                    shutil.copyfileobj(source, target, 1024**2)
                if digest(staged) != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
        # Verify every file before installing any. Never extract code or replace a local file.
        for name in pending:
            dest = root / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with (temporary / name).open("rb") as source, dest.open("xb") as target:
                shutil.copyfileobj(source, target, 1024**2)
    print(f"Installed and verified {len(pending)} demo files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Use an existing RoadSense-demo.zip instead of downloading."
    )
    try:
        restore(ROOT, parser.parse_args().archive)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Demo setup failed. {error}") from error
