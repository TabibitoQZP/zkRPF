#!/usr/bin/env python3
"""Download and unpack the TEXMEX SIFT1M/GIST1M ANN datasets."""

import argparse
import json
import shutil
import subprocess
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    url: str
    archive_name: str
    files: tuple[str, ...]
    compressed_bytes: int


DATASETS = {
    "sift": DatasetSpec(
        name="sift",
        url="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz",
        archive_name="sift.tar.gz",
        files=(
            "sift_base.fvecs",
            "sift_query.fvecs",
            "sift_groundtruth.ivecs",
            "sift_learn.fvecs",
        ),
        compressed_bytes=168_280_445,
    ),
    "gist": DatasetSpec(
        name="gist",
        url="ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz",
        archive_name="gist.tar.gz",
        files=(
            "gist_base.fvecs",
            "gist_query.fvecs",
            "gist_groundtruth.ivecs",
            "gist_learn.fvecs",
        ),
        compressed_bytes=2_740_172_684,
    ),
}


def parse_dataset_list(value: str) -> list[str]:
    names = [part.strip().lower() for part in value.split(",") if part.strip()]
    unknown = sorted(set(names) - set(DATASETS))
    if unknown:
        raise SystemExit(f"unknown dataset(s): {', '.join(unknown)}")
    return names


def run_curl(url: str, target: Path) -> bool:
    curl = shutil.which("curl")
    if curl is None:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            curl,
            "--fail",
            "--location",
            "--continue-at",
            "-",
            "--output",
            str(target),
            url,
        ],
        check=True,
    )
    return True


def download_with_urllib(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp.replace(target)


def download_archive(spec: DatasetSpec, raw_dir: Path, force: bool, no_curl: bool) -> Path:
    archive = raw_dir / spec.archive_name
    if archive.exists() and not force and archive.stat().st_size >= spec.compressed_bytes:
        print(f"[skip] {archive} already exists")
        return archive

    if archive.exists() and force:
        archive.unlink()
    elif archive.exists():
        print(
            f"[resume] {archive} has {archive.stat().st_size} of "
            f"{spec.compressed_bytes} expected bytes"
        )

    print(f"[download] {spec.name}: {spec.url}")
    if no_curl or not run_curl(spec.url, archive):
        download_with_urllib(spec.url, archive)
    return archive


def safe_extract_tar(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if destination != target and destination not in target.parents:
                raise RuntimeError(f"refusing unsafe archive member: {member.name}")
        tar.extractall(destination)


def find_file(root: Path, filename: str) -> Path | None:
    matches = list(root.rglob(filename))
    if not matches:
        return None
    matches.sort(key=lambda path: len(path.parts))
    return matches[0]


def normalize_layout(spec: DatasetSpec, data_dir: Path) -> dict[str, str]:
    dataset_dir = data_dir / spec.name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    resolved = {}

    for filename in spec.files:
        target = dataset_dir / filename
        if not target.exists():
            source = find_file(data_dir, filename)
            if source is None:
                raise FileNotFoundError(f"missing {filename} after extraction")
            if source.resolve() != target.resolve():
                shutil.move(str(source), str(target))
        resolved[filename] = str(target)

    return resolved


def write_manifest(data_dir: Path, entries: dict[str, dict[str, object]]) -> None:
    manifest = data_dir / "manifest.json"
    current = {}
    if manifest.exists():
        current = json.loads(manifest.read_text())
    current.setdefault("datasets", {}).update(entries)
    current["updated_at_unix"] = int(time.time())
    manifest.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TEXMEX SIFT1M/GIST1M data.")
    parser.add_argument("--datasets", default="sift,gist", help="Comma-separated: sift,gist.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true", help="Re-download existing archives.")
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-curl", action="store_true", help="Use urllib instead of curl.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    selected = parse_dataset_list(args.datasets)

    manifest_entries: dict[str, dict[str, object]] = {}
    for name in selected:
        spec = DATASETS[name]
        archive = raw_dir / spec.archive_name
        print(
            f"{spec.name}: archive={archive} compressed_bytes={spec.compressed_bytes} "
            f"target_dir={data_dir / spec.name}"
        )
        if args.dry_run:
            continue

        archive = download_archive(spec, raw_dir, args.force, args.no_curl)
        if not args.skip_extract:
            print(f"[extract] {archive} -> {data_dir}")
            safe_extract_tar(archive, data_dir)
            paths = normalize_layout(spec, data_dir)
        else:
            paths = {}

        manifest_entries[spec.name] = {
            "url": spec.url,
            "archive": str(archive),
            "compressed_bytes": spec.compressed_bytes,
            "files": paths,
        }

    if manifest_entries and not args.dry_run:
        write_manifest(data_dir, manifest_entries)


if __name__ == "__main__":
    main()
