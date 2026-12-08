"""Publication-quality matplotlib visualizations and Markdown summary tables for grpo-rlvr."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from grpo_rlvr.utils.logging import JSONLLogger

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf"]


def _as_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _load_metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    return JSONLLogger(path).read_all()


def _load_eval_summary(run_dir: Path) -> dict[str, Any] | None:
    for candidate in (run_dir / "eval" / "summary.json", run_dir / "summary.json"):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return None


def _extract_series(
    rows: list[dict[str, Any]], key: str, x_key: str = "step"
) -> tuple[list[float], list[float]]:
    """Extract `(x, y)` series, deduplicating by `x` (keeping latest) and sorting ascending."""
    by_x: dict[float, float] = {}
    for row in rows:
        x_val = _as_float(row.get(x_key))
        y_val = _as_float(row.get(key))
        if x_val is not None and y_val is not None:
            by_x[x_val] = y_val
    if not by_x:
        return [], []
    xs = sorted(by_x.keys())
    ys = [by_x[x] for x in xs]
    return xs, ys


def _ema(values: Sequence[float], alpha: float = 0.25) -> list[float]:
    if not values or alpha <= 0.0 or alpha >= 1.0:
        return list(values)
    out: list[float] = []
    acc = float(values[0])
    for v in values:
        acc = alpha * float(v) + (1.0 - alpha) * acc
        out.append(acc)
    return out


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _safe_legend(ax: plt.Axes, **kwargs: Any) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(**kwargs)


def _plot_curve(
    ax: plt.Axes,
    xs: list[float],
    ys: list[float],
    *,
    label: str,
    color: str,
    linestyle: str = "-",
    smooth: bool = True,
    marker: str | None = None,
) -> None:
    if not xs:
        return
    if smooth and len(ys) >= 6:
        ax.plot(xs, ys, color=color, alpha=0.22, linewidth=1.0, linestyle=linestyle)
        ax.plot(xs, _ema(ys), color=color, linewidth=2.0, linestyle=linestyle, label=label)
    else:
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2.0,
            linestyle=linestyle,
            marker=marker,
            markersize=4,
            label=label,
        )


def plot_method_comparison(
    outputs_root: Path,
    out_path: Path,
    runs: Sequence[tuple[str, str]] = (
        ("00_base_eval", "Base"),
        ("01_sft", "SFT"),
        ("02_dpo", "DPO"),
        ("03_grpo_main", "GRPO"),
        ("05_dr_grpo_beta0", "Dr. GRPO"),
    ),
) -> Path | None:
    """Bar chart comparing Base, SFT, DPO, GRPO, and Dr. GRPO on val pass@1, pass@8, format, length."""
    labels: list[str] = []
    pass1: list[float] = []
    pass8: list[float | None] = []
    fmt: list[float] = []
    length: list[float] = []

    for run_id, label in runs:
        summary = _load_eval_summary(outputs_root / run_id)
        if summary is None:
            continue
        labels.append(label)
        pass_k = summary.get("pass_at_k") or {}
        p1 = _as_float(pass_k.get("pass@1"))
        p8 = _as_float(pass_k.get("pass@8"))
        pass1.append(100.0 * (p1 if p1 is not None else 0.0))
        pass8.append(100.0 * p8 if p8 is not None else None)
        fmt_val = _as_float(summary.get("format_rate"))
        fmt.append(100.0 * (fmt_val if fmt_val is not None else 0.0))
        len_val = _as_float(summary.get("mean_length_all"))
        length.append(len_val if len_val is not None else 0.0)

    if not labels:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    x = list(range(len(labels)))
    has_any_pass8 = any(v is not None for v in pass8)

    # Panel 1: pass@1 and optional pass@8 (never substitute pass@1 for missing pass@8)
    if has_any_pass8:
        width = 0.36
        axes[0].bar([i - width / 2 for i in x], pass1, width, label="pass@1", color=PALETTE[0])
        p8_x = [i + width / 2 for i, v in zip(x, pass8, strict=True) if v is not None]
        p8_y = [v for v in pass8 if v is not None]
        axes[0].bar(p8_x, p8_y, width, label="pass@8", color=PALETTE[2])
    else:
        axes[0].bar(x, pass1, width=0.52, label="pass@1", color=PALETTE[0])
    axes[0].set_xticks(x, labels, rotation=15)
    _style_ax(axes[0], "Countdown Accuracy (val)", "Method", "Accuracy (%)")
    _safe_legend(axes[0], frameon=False)

    # Panel 2: Format rate
    axes[1].bar(x, fmt, width=0.52, color=PALETTE[3])
    axes[1].set_xticks(x, labels, rotation=15)
    axes[1].set_ylim(0, 105)
    _style_ax(axes[1], "Format Compliance (val)", "Method", "Format Rate (%)")

    # Panel 3: Mean completion length
    axes[2].bar(x, length, width=0.52, color=PALETTE[4])
    axes[2].set_xticks(x, labels, rotation=15)
    _style_ax(axes[2], "Mean Completion Length (val)", "Method", "Tokens")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_grpo_vs_dr_grpo(
    outputs_root: Path,
    out_path: Path,
    runs: Sequence[tuple[str, str]] = (
        ("04_grpo_beta0", "GRPO (beta=0.0)"),
        ("05_dr_grpo_beta0", "Dr. GRPO (beta=0.0)"),
        ("03_grpo_main", "GRPO (beta=0.04)"),
        ("06_dr_grpo_beta001", "Dr. GRPO (beta=0.01)"),
    ),
) -> Path | None:
    """Compare GRPO vs Dr. GRPO on reward, val_fast/pass@1, and correct vs incorrect lengths."""
    loaded = [(label, _load_metrics(outputs_root / run_id)) for run_id, label in runs]
    loaded = [(label, rows) for label, rows in loaded if rows]
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    for idx, (label, rows) in enumerate(loaded):
        color = PALETTE[idx % len(PALETTE)]
        xs, ys = _extract_series(rows, "reward/mean")
        _plot_curve(axes[0], xs, ys, label=label, color=color)

        vxs, vys = _extract_series(rows, "val_fast/pass@1")
        _plot_curve(
            axes[1],
            vxs,
            [100.0 * v for v in vys],
            label=label,
            color=color,
            smooth=False,
            marker="o",
        )

        cxs, cys = _extract_series(rows, "length/mean_correct")
        ixs, iys = _extract_series(rows, "length/mean_incorrect")
        _plot_curve(axes[2], cxs, cys, label=f"{label} (ok)", color=color, linestyle="-")
        _plot_curve(axes[2], ixs, iys, label=f"{label} (wrong)", color=color, linestyle="--")

    _style_ax(axes[0], "Training Reward", "Step", "Mean Reward")
    _style_ax(axes[1], "Validation pass@1 (val_fast)", "Step", "pass@1 (%)")
    _style_ax(axes[2], "Length Bias: Correct vs Incorrect", "Step", "Mean Completion Tokens")
    _safe_legend(axes[0], frameon=False, fontsize=8)
    _safe_legend(axes[1], frameon=False, fontsize=8)
    _safe_legend(axes[2], frameon=False, fontsize=7.2, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_kl_ablation(
    outputs_root: Path,
    out_path: Path,
    runs: Sequence[tuple[str, str]] = (
        ("03_grpo_main", "k3 (Schulman, low-var >= 0)"),
        ("07_ablation_kl_k1", "k1 (score-function stop_grad)"),
    ),
) -> Path | None:
    """Compare k1 vs k3 KL estimators on KL estimate, reward, and gradient norm."""
    loaded = [(label, _load_metrics(outputs_root / run_id)) for run_id, label in runs]
    loaded = [(label, rows) for label, rows in loaded if rows]
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    axes[0].axhline(0.0, color="black", linewidth=0.9, linestyle=":")

    for idx, (label, rows) in enumerate(loaded):
        color = PALETTE[idx % len(PALETTE)]
        for ax, metric, smooth in (
            (axes[0], "optim/kl", False),
            (axes[1], "reward/mean", True),
            (axes[2], "optim/grad_norm", True),
        ):
            xs, ys = _extract_series(rows, metric)
            _plot_curve(ax, xs, ys, label=label, color=color, smooth=smooth)

    _style_ax(axes[0], "KL Estimator Value (raw)", "Step", "KL Estimate")
    _style_ax(axes[1], "Training Reward", "Step", "Mean Reward")
    _style_ax(axes[2], "Gradient Norm", "Step", "Grad Norm (L2)")
    for ax in axes:
        _safe_legend(ax, frameon=False, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_beta_ablation(
    outputs_root: Path,
    out_path: Path,
    runs: Sequence[tuple[str, str]] = (
        ("04_grpo_beta0", "beta = 0.0"),
        ("08_ablation_beta001", "beta = 0.01"),
        ("03_grpo_main", "beta = 0.04"),
        ("09_ablation_beta02", "beta = 0.2"),
    ),
) -> Path | None:
    """Compare KL penalty coefficient beta on reward, KL drift, and policy entropy."""
    loaded = [(label, _load_metrics(outputs_root / run_id)) for run_id, label in runs]
    loaded = [(label, rows) for label, rows in loaded if rows]
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    for idx, (label, rows) in enumerate(loaded):
        color = PALETTE[idx % len(PALETTE)]
        for ax, metric in (
            (axes[0], "reward/mean"),
            (axes[1], "optim/kl"),
            (axes[2], "policy/entropy"),
        ):
            xs, ys = _extract_series(rows, metric)
            _plot_curve(ax, xs, ys, label=label, color=color)

    _style_ax(axes[0], "Training Reward", "Step", "Mean Reward")
    _style_ax(axes[1], "KL Drift vs Reference Policy", "Step", "KL(pi || pi_ref)")
    _style_ax(axes[2], "Policy Entropy (Collapse Diagnostic)", "Step", "Token Entropy (nats)")
    for ax in axes:
        _safe_legend(ax, frameon=False, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_group_size_ablation(
    outputs_root: Path,
    out_path: Path,
    runs: Sequence[tuple[str, str]] = (
        ("10_ablation_g4", "G = 4 (8 prompts/step)"),
        ("03_grpo_main", "G = 8 (4 prompts/step)"),
        ("11_ablation_g16", "G = 16 (2 prompts/step)"),
    ),
) -> Path | None:
    """Compare group size G at fixed rollout budget (32 samples/step)."""
    loaded = [(label, _load_metrics(outputs_root / run_id)) for run_id, label in runs]
    loaded = [(label, rows) for label, rows in loaded if rows]
    if not loaded:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    for idx, (label, rows) in enumerate(loaded):
        color = PALETTE[idx % len(PALETTE)]
        zxs, zys = _extract_series(rows, "group/zero_std_fraction")
        _plot_curve(axes[0], zxs, [100.0 * z for z in zys], label=label, color=color)

        rxs, rys = _extract_series(rows, "reward/mean")
        _plot_curve(axes[1], rxs, rys, label=label, color=color)

        vxs, vys = _extract_series(rows, "val_fast/pass@1")
        _plot_curve(
            axes[2],
            vxs,
            [100.0 * v for v in vys],
            label=label,
            color=color,
            smooth=False,
            marker="o",
        )

    _style_ax(axes[0], "Degenerate Groups (std == 0)", "Step", "Zero-Std Groups (%)")
    _style_ax(axes[1], "Training Reward", "Step", "Mean Reward")
    _style_ax(axes[2], "Validation pass@1 (val_fast)", "Step", "pass@1 (%)")
    for ax in axes:
        _safe_legend(ax, frameon=False, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _fmt_metric(val: float | None, scale: float = 1.0) -> str:
    if val is None:
        return "—"
    return f"{val * scale:.1f}"


def build_results_markdown_table(
    outputs_root: Path,
    run_order: Sequence[tuple[str, str]] = (
        ("00_base_eval", "Base (Qwen2.5-1.5B)"),
        ("01_sft", "SFT"),
        ("02_dpo", "DPO (from SFT-merged)"),
        ("03_grpo_main", "GRPO (beta=0.04, k3, G=8)"),
        ("04_grpo_beta0", "GRPO (beta=0.0, G=8)"),
        ("05_dr_grpo_beta0", "Dr. GRPO (beta=0.0, G=8)"),
        ("06_dr_grpo_beta001", "Dr. GRPO (beta=0.01, G=8)"),
        ("07_ablation_kl_k1", "GRPO (KL=k1, beta=0.04)"),
        ("08_ablation_beta001", "GRPO (beta=0.01)"),
        ("09_ablation_beta02", "GRPO (beta=0.2)"),
        ("10_ablation_g4", "GRPO (G=4)"),
        ("11_ablation_g16", "GRPO (G=16)"),
    ),
) -> str:
    """Build a GitHub-flavored Markdown results table from saved eval summaries."""
    header = (
        "| Run | pass@1 (%) | pass@8 (%) | Format (%) | Mean Len | Len (Correct) | Len (Wrong) | Zero-Std (%) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for run_id, display in run_order:
        summary = _load_eval_summary(outputs_root / run_id)
        if summary is None:
            continue
        pass_k = summary.get("pass_at_k") or {}
        p1 = _fmt_metric(_as_float(pass_k.get("pass@1")), 100.0)
        p8 = _fmt_metric(_as_float(pass_k.get("pass@8")), 100.0)
        fmt = _fmt_metric(_as_float(summary.get("format_rate")), 100.0)
        len_all = _fmt_metric(_as_float(summary.get("mean_length_all")))
        len_ok = _fmt_metric(_as_float(summary.get("mean_length_correct")))
        len_bad = _fmt_metric(_as_float(summary.get("mean_length_incorrect")))
        zstd = _fmt_metric(_as_float(summary.get("zero_std_fraction")), 100.0)
        lines.append(
            f"| {display} | {p1} | {p8} | {fmt} | {len_all} | {len_ok} | {len_bad} | {zstd} |"
        )
    return "\n".join(lines) + "\n"


def generate_all_plots(
    outputs_root: str | Path,
    figures_dir: str | Path,
) -> dict[str, Path]:
    """Generate all available summary figures and return `{name: path}`."""
    root = Path(outputs_root)
    figs = Path(figures_dir)
    figs.mkdir(parents=True, exist_ok=True)

    builders = {
        "method_comparison": (plot_method_comparison, figs / "01_method_comparison.png"),
        "grpo_vs_dr_grpo": (plot_grpo_vs_dr_grpo, figs / "02_grpo_vs_dr_grpo.png"),
        "kl_ablation": (plot_kl_ablation, figs / "03_kl_ablation_k1_vs_k3.png"),
        "beta_ablation": (plot_beta_ablation, figs / "04_beta_ablation_entropy.png"),
        "group_size_ablation": (plot_group_size_ablation, figs / "05_group_size_ablation.png"),
    }
    produced: dict[str, Path] = {}
    for name, (fn, path) in builders.items():
        res = fn(root, path)
        if res is not None:
            produced[name] = res
    return produced
