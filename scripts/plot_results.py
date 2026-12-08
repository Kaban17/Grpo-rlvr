#!/usr/bin/env python3
"""Generate all summary figures and the Markdown results table from experiment outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from grpo_rlvr.utils.plotting import build_results_markdown_table, generate_all_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot grpo-rlvr experiment results.")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--figures-dir", type=str, default="assets/figures")
    parser.add_argument("--table-out", type=str, default="assets/results_table.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    figures_dir = Path(args.figures_dir)

    produced = generate_all_plots(outputs_dir, figures_dir)
    for name, path in produced.items():
        print(f"[plot_results] Saved {name}: {path}")

    table_md = build_results_markdown_table(outputs_dir)
    table_path = Path(args.table_out)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table_md, encoding="utf-8")
    print(f"[plot_results] Saved Markdown table to {table_path}\n")
    print(table_md)


if __name__ == "__main__":
    main()
