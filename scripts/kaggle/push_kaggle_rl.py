"""Push DM100 3D v3.0.0 RL PPO training to the single reusable Kaggle GPU worker.

Strictly reuses ONE fixed GPU notebook (`dongmyungpark/dm100-3d-gpu-rl-worker-0`,
`enable_gpu: true`), bumping its version instead of creating extra notebooks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent / "run_rl_train_template.py"


def _resolve_kaggle_cli() -> str:
    py_dir = Path(sys.executable).resolve().parent
    for name in ("kaggle.exe", "kaggle"):
        cand = py_dir / name
        if cand.exists():
            return str(cand)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError("Kaggle CLI not found.")


def _resolve_username(explicit: str | None) -> str:
    if explicit:
        return explicit
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if kj.exists():
        user = str(json.loads(kj.read_text(encoding="utf-8")).get("username", "")).strip()
        if user:
            return user
    raise SystemExit("Kaggle username missing and ~/.kaggle/kaggle.json not found.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push v3.0 RL training to single Kaggle GPU worker."
    )
    parser.add_argument("--username", default=None)
    parser.add_argument(
        "--repo-url", default="https://github.com/Dongmyung378/DM100-3D-Rocket-Recovery.git"
    )
    parser.add_argument("--repo-ref", required=True, help="Exact 40-char Git SHA to checkout")
    parser.add_argument("--pure-steps", type=int, default=4_000_000)
    parser.add_argument("--residual-steps", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=30301)
    parser.add_argument("--slug", default="dm100-3d-gpu-rl-worker-0")
    parser.add_argument("--stage-dir", type=Path, default=Path("artifacts/kaggle_stage"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    username = _resolve_username(args.username)
    sdir = args.stage_dir / args.slug
    sdir.mkdir(parents=True, exist_ok=True)

    src = TEMPLATE.read_text(encoding="utf-8")
    env_block = (
        "\nimport os as _dm100_os\n"
        f"_dm100_os.environ['DM100_REPO_URL'] = {args.repo_url!r}\n"
        f"_dm100_os.environ['DM100_REPO_REF'] = {args.repo_ref!r}\n"
        f"_dm100_os.environ['DM100_RL_PURE_STEPS'] = '{args.pure_steps}'\n"
        f"_dm100_os.environ['DM100_RL_RESIDUAL_STEPS'] = '{args.residual_steps}'\n"
        f"_dm100_os.environ['DM100_RL_SEED'] = '{args.seed}'\n"
    )
    future_line = "from __future__ import annotations\n"
    script_src = (
        src.replace(future_line, future_line + env_block, 1)
        if future_line in src
        else env_block + "\n" + src
    )
    (sdir / "train_rl.py").write_text(script_src, encoding="utf-8")

    meta = {
        "id": f"{username}/{args.slug}",
        "title": "DM100 3D GPU RL Worker 0",
        "code_file": "train_rl.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Prepared GPU RL worker ({username}/{args.slug}) -> {sdir}")
    if not args.dry_run:
        subprocess.run([_resolve_kaggle_cli(), "kernels", "push", "-p", str(sdir)], check=True)


if __name__ == "__main__":
    main()
