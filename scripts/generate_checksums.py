"""Generate or verify SHA-256 integrity manifest (`CHECKSUMS.sha256`) for certified artifacts."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


_TEXT_SUFFIXES = {".md", ".json", ".yaml", ".yml", ".txt", ".tex", ".py", ".cff", ".csv"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(data)
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_manifest(targets: list[Path], out_file: Path, *, root: Path = REPO_ROOT) -> int:
    entries: list[str] = []
    for t in sorted(targets):
        if t.is_dir():
            files = sorted(p for p in t.rglob("*") if p.is_file() and p.name != out_file.name)
        elif t.is_file():
            files = [t]
        else:
            continue
        for f in files:
            rel = f.resolve().relative_to(root.resolve()).as_posix()
            entries.append(f"{sha256_file(f)}  {rel}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(entries) + "\n", encoding="utf-8", newline="\n")
    print(f"[CHECKSUMS] Wrote {len(entries)} entries to {out_file}")
    return len(entries)


def verify_manifest(manifest: Path, *, root: Path = REPO_ROOT) -> list[str]:
    failures: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(None, 1)
        target = root / rel.strip()
        if not target.exists():
            failures.append(f"MISSING: {rel}")
            continue
        actual = sha256_file(target)
        if actual != digest:
            failures.append(f"MISMATCH: {rel} (expected {digest[:12]}, got {actual[:12]})")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or verify CHECKSUMS.sha256.")
    ap.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "docs" / "engineering" / "CHECKSUMS.sha256"
    )
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("paths", nargs="*", type=Path)
    args = ap.parse_args(argv)

    if args.verify:
        fails = verify_manifest(args.manifest)
        if fails:
            for f in fails:
                print(f"[CHECKSUM FAIL] {f}", file=sys.stderr)
            return 1
        print(f"[CHECKSUM PASS] Verified {args.manifest}")
        return 0

    targets = args.paths or [
        REPO_ROOT / "configs" / "requirements_dm100_r.yaml",
        REPO_ROOT / "configs" / "vehicle_dm100_r.yaml",
        REPO_ROOT / "docs" / "engineering",
    ]
    generate_manifest(targets, args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
