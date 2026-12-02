#!/usr/bin/env python3
"""One-off migration of the gitignored artifacts to the grouped layout (idempotent).

    data/processed/*            -> data/processed/base/
    data/processed_<variant>/   -> data/processed/<variant>/   (synthetic -> base_synthetic)
    runs/ae_*       -> runs/ae/ae_*
    runs/baseline_* -> runs/baselines/baseline_*
    runs/sup_*      -> runs/supervised/sup_*

Paths stored inside the moved artifacts (``config.toml`` snapshots, ``data_report.json``,
``metrics.json``, ``train_summary.json``) are rewritten to the new layout. Text files are replaced
atomically (new inode), so a hard-link backup (``cp -al data runs backup/``) keeps the old content.

Usage: python3 scripts/migrate_layout.py            # dry run: print what would change
       python3 scripts/migrate_layout.py --apply
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

RUN_FAMILIES = {"ae_": "ae", "baseline_": "baselines", "sup_": "supervised"}
TEXT_SUFFIXES = {".json", ".toml", ".md"}
# order matters; every rule is a no-op on already migrated text
CONTENT_RULES = [
    (r"data/processed_(synthetic|dseed\d+)", r"data/processed/base_\1"),
    (r"data/processed_([a-z0-9][a-z0-9_]*)", r"data/processed/\1"),
    (r"data/processed(?=[\"'\s,]|$)", "data/processed/base"),
    (
        r"data/processed/(data_report\.json|splits\.npz|scaler\.joblib|feature_names\.json|figures)",
        r"data/processed/base/\1",
    ),
    (r"runs/ae_", "runs/ae/ae_"),
    (r"runs/baseline_", "runs/baselines/baseline_"),
    (r"runs/sup_", "runs/supervised/sup_"),
]


def rewrite_text(s: str) -> str:
    for a, b in CONTENT_RULES:
        s = re.sub(a, b, s)
    return s


def plan_moves(root: Path) -> list[tuple[Path, Path]]:
    moves: list[tuple[Path, Path]] = []
    proc = root / "data" / "processed"
    if proc.is_dir():
        for e in sorted(proc.iterdir()):
            if e.name not in {"base", ".gitkeep"} and not (proc / "base" / e.name).exists():
                moves.append((e, proc / "base" / e.name))
    for d in sorted((root / "data").glob("processed_*")):
        variant = d.name[len("processed_") :]
        if variant == "synthetic" or re.fullmatch(r"dseed\d+(_synthetic)?", variant):
            variant = f"base_{variant}"
        moves.append((d, proc / variant))
    runs = root / "runs"
    if runs.is_dir():
        for d in sorted(runs.iterdir()):
            for prefix, folder in RUN_FAMILIES.items():
                if d.is_dir() and d.name.startswith(prefix):
                    moves.append((d, runs / folder / d.name))
    return moves


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--apply", action="store_true", help="really move and rewrite (default: dry run)"
    )
    ap.add_argument("--root", default=".", help="project root (default: cwd)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    moves = plan_moves(root)
    for src, dst in moves:
        verb = "mv" if args.apply else "would mv"
        print(f"{verb} {src.relative_to(root)} -> {dst.relative_to(root)}")
        if args.apply:
            if dst.exists():
                sys.exit(f"refusing to overwrite {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    changed = 0
    for top in ("data/processed", "runs"):
        for p in sorted((root / top).rglob("*")):
            if p.is_file() and p.suffix in TEXT_SUFFIXES:
                old = p.read_text()
                new = rewrite_text(old)
                if new != old:
                    changed += 1
                    if args.apply:
                        tmp = p.with_name(p.name + ".tmp")
                        tmp.write_text(new)
                        os.replace(tmp, p)  # new inode: hard-link backups keep the old content
    print(f"{len(moves)} moves, {changed} text files {'rewritten' if args.apply else 'to rewrite'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
