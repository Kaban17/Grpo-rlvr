"""Tests for Step 8: YAML experiment configs, plotting module, and CLI dry-run on CPU."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from grpo_rlvr.config import load_config
from grpo_rlvr.utils.logging import JSONLLogger
from grpo_rlvr.utils.plotting import build_results_markdown_table, generate_all_plots

REPO_ROOT = Path(__file__).resolve().parent.parent


def _save_tiny_qwen_model(model_dir: Path) -> Path:
    torch.manual_seed(0)
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<unk>": 2,
        "<reasoning>": 3,
        "</reasoning>": 4,
        "<answer>": 5,
        "</answer>": 6,
        "User:": 7,
        "Assistant:": 8,
        "Numbers:": 9,
        "Target:": 10,
        "Step": 11,
        "+": 12,
        "-": 13,
        "*": 14,
        "/": 15,
    }
    for n in range(1, 30):
        vocab[str(n)] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    model = Qwen2ForCausalLM(cfg)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return model_dir


def test_all_experiment_yaml_configs_load_and_match_matrix():
    exp_dir = REPO_ROOT / "configs" / "experiments"
    yamls = sorted(exp_dir.glob("*.yaml"))
    assert len(yamls) == 12

    loaded = {p.stem: load_config(p) for p in yamls}

    for stem, cfg in loaded.items():
        assert cfg.run_name == stem
        assert cfg.output_dir == f"outputs/{stem}"

    assert loaded["00_base_eval"].lora.enabled is False
    assert loaded["01_sft"].sft.lr == 2e-4
    assert loaded["02_dpo"].model.model_name_or_path == "outputs/01_sft/merged"
    assert loaded["02_dpo"].dpo.beta == 0.1

    # Verify fixed rollout budget prompts_per_step * group_size == 32 across all GRPO runs
    grpo_runs = [k for k in loaded if k >= "03_"]
    assert len(grpo_runs) == 9
    for name in grpo_runs:
        g = loaded[name].grpo
        assert g.prompts_per_step * g.group_size == 32

    assert loaded["03_grpo_main"].grpo.total_steps == 150
    assert loaded["03_grpo_main"].grpo.beta == 0.04
    assert loaded["03_grpo_main"].grpo.kl_estimator == "k3"
    assert loaded["03_grpo_main"].grpo.dr_grpo is False

    assert loaded["04_grpo_beta0"].grpo.total_steps == 150
    assert loaded["04_grpo_beta0"].grpo.beta == 0.0
    assert loaded["05_dr_grpo_beta0"].grpo.total_steps == 150
    assert loaded["05_dr_grpo_beta0"].grpo.dr_grpo is True
    assert loaded["05_dr_grpo_beta0"].grpo.beta == 0.0
    assert loaded["06_dr_grpo_beta001"].grpo.total_steps == 120
    assert loaded["06_dr_grpo_beta001"].grpo.dr_grpo is True
    assert loaded["06_dr_grpo_beta001"].grpo.beta == 0.01
    assert loaded["07_ablation_kl_k1"].grpo.total_steps == 120
    assert loaded["07_ablation_kl_k1"].grpo.kl_estimator == "k1"
    assert loaded["08_ablation_beta001"].grpo.total_steps == 120
    assert loaded["08_ablation_beta001"].grpo.beta == 0.01
    assert loaded["09_ablation_beta02"].grpo.total_steps == 120
    assert loaded["09_ablation_beta02"].grpo.beta == 0.2
    assert loaded["10_ablation_g4"].grpo.total_steps == 120
    assert loaded["10_ablation_g4"].grpo.group_size == 4
    assert loaded["11_ablation_g16"].grpo.total_steps == 120
    assert loaded["11_ablation_g16"].grpo.group_size == 16


def test_plotting_all_five_figures_and_markdown_table(tmp_path: Path):
    outputs_root = tmp_path / "outputs"
    figures_dir = tmp_path / "figures"

    # Synthetic eval summaries for all 5 main methods
    eval_runs = {
        "00_base_eval": (0.08, 0.25, 0.60, 110.0),
        "01_sft": (0.28, 0.52, 0.96, 85.0),
        "02_dpo": (0.34, 0.58, 0.97, 88.0),
        "03_grpo_main": (0.48, 0.72, 0.98, 124.0),
        "05_dr_grpo_beta0": (0.51, 0.74, 0.98, 92.0),
    }
    for run_id, (p1, p8, fmt, mean_len) in eval_runs.items():
        ed = outputs_root / run_id / "eval"
        ed.mkdir(parents=True, exist_ok=True)
        (ed / "summary.json").write_text(
            json.dumps(
                {
                    "pass_at_k": {"pass@1": p1, "pass@8": p8},
                    "format_rate": fmt,
                    "mean_length_all": mean_len,
                    "mean_length_correct": mean_len - 10.0,
                    "mean_length_incorrect": mean_len + 15.0,
                    "zero_std_fraction": 0.25,
                }
            ),
            encoding="utf-8",
        )

    # Synthetic training metrics for GRPO, Dr. GRPO, and all ablations
    train_runs = [
        "03_grpo_main",
        "04_grpo_beta0",
        "05_dr_grpo_beta0",
        "06_dr_grpo_beta001",
        "07_ablation_kl_k1",
        "08_ablation_beta001",
        "09_ablation_beta02",
        "10_ablation_g4",
        "11_ablation_g16",
    ]
    for idx, run_id in enumerate(train_runs):
        logger = JSONLLogger(outputs_root / run_id / "metrics.jsonl")
        for step in range(1, 11):
            kl_val = (-0.05 if step % 2 == 0 else 0.08) if "k1" in run_id else 0.02 * step
            rec = {
                "step": step,
                "reward/mean": 0.1 + 0.04 * step + 0.01 * idx,
                "optim/kl": kl_val,
                "optim/grad_norm": 0.5 + 0.05 * idx,
                "policy/entropy": max(0.2, 1.5 - 0.08 * step),
                "group/zero_std_fraction": max(0.1, 0.6 - 0.03 * step),
                "length/mean_correct": None if step == 1 else 70.0 + step,
                "length/mean_incorrect": 90.0 + 3.0 * step,
            }
            if step in (5, 10):
                rec["val_fast/pass@1"] = 0.15 + 0.03 * step
            logger.log(rec)

    produced = generate_all_plots(outputs_root, figures_dir)
    assert set(produced.keys()) == {
        "method_comparison",
        "grpo_vs_dr_grpo",
        "kl_ablation",
        "beta_ablation",
        "group_size_ablation",
    }
    for path in produced.values():
        assert path.exists() and path.stat().st_size > 1000

    table = build_results_markdown_table(outputs_root)
    assert "Base (Qwen2.5-1.5B)" in table
    assert "Dr. GRPO (beta=0.0, G=8)" in table


def test_plotting_edge_cases_empty_none_missing_pass8_and_duplicate_steps(tmp_path: Path):
    from grpo_rlvr.utils.plotting import _extract_series

    # 1. Empty outputs_root produces no figures without error
    empty_out = tmp_path / "empty_out"
    empty_out.mkdir()
    assert generate_all_plots(empty_out, tmp_path / "empty_figs") == {}

    # 2. Missing pass@8 and None fields in summary.json never crash or fake pass@8
    out_root = tmp_path / "edge_out"
    ed = out_root / "00_base_eval" / "eval"
    ed.mkdir(parents=True)
    (ed / "summary.json").write_text(
        json.dumps(
            {
                "pass_at_k": {"pass@1": 0.25},
                "format_rate": None,
                "mean_length_all": 42.0,
                "mean_length_correct": None,
                "mean_length_incorrect": 42.0,
                "zero_std_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )
    table = build_results_markdown_table(out_root)
    assert "| Base (Qwen2.5-1.5B) | 25.0 | — | — | 42.0 | — | 42.0 | 50.0 |" in table

    # 3. Duplicate / non-monotonic steps deduplicate cleanly & missing val_fast emits no UserWarning
    logger = JSONLLogger(out_root / "03_grpo_main" / "metrics.jsonl")
    for step, reward in [(1, 0.1), (2, 0.2), (3, 0.3), (2, 0.25), (3, 0.35)]:
        logger.log(
            {
                "step": step,
                "reward/mean": reward,
                "optim/kl": 0.01,
                "optim/grad_norm": 0.5,
                "policy/entropy": 1.0,
                "group/zero_std_fraction": 0.2,
                "length/mean_correct": None,
                "length/mean_incorrect": 50.0,
            }
        )
    xs, ys = _extract_series(logger.read_all(), "reward/mean")
    assert xs == [1.0, 2.0, 3.0]
    assert ys == [0.1, 0.25, 0.35]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        produced = generate_all_plots(out_root, tmp_path / "edge_figs")
    assert "method_comparison" in produced
    assert "grpo_vs_dr_grpo" in produced
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert user_warnings == []


def test_cli_scripts_end_to_end_cpu_dry_run(tmp_path: Path):
    model_dir = _save_tiny_qwen_model(tmp_path / "tiny_qwen")
    data_dir = tmp_path / "data"
    out_root = tmp_path / "outputs"
    figs_dir = tmp_path / "figures"

    # Write a tiny CPU config for CLI dry-run
    cfg_path = tmp_path / "tiny_cfg.yaml"
    cfg_data = {
        "run_name": "tiny_dry_run",
        "output_dir": str(out_root / "tiny"),
        "seed": 42,
        "model": {
            "model_name_or_path": str(model_dir),
            "dtype": "float32",
            "attn_implementation": "sdpa",
            "gradient_checkpointing": False,
        },
        "lora": {
            "enabled": True,
            "r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
        "data": {
            "data_dir": str(data_dir),
            "num_train": 6,
            "num_val": 4,
            "num_val_fast": 2,
            "one_shot": False,
            "prefill_reasoning": True,
            "seed": 42,
        },
        "eval": {
            "num_samples": 2,
            "pass_k": [1, 2],
            "batch_size": 4,
            "max_new_tokens": 6,
            "temperature": 0.8,
            "fast_num_samples": 1,
            "fast_temperature": 0.0,
        },
        "sft": {
            "num_examples": 4,
            "epochs": 1,
            "batch_size": 4,
            "micro_batch_size": 2,
            "lr": 1e-2,
            "max_seq_len": 128,
            "log_every": 1,
        },
        "dpo": {
            "pairs_path": str(data_dir / "dpo_pairs.jsonl"),
            "beta": 0.1,
            "epochs": 1,
            "batch_size": 2,
            "micro_batch_size": 1,
            "lr": 1e-3,
            "max_seq_len": 128,
            "log_every": 1,
        },
        "grpo": {
            "total_steps": 1,
            "prompts_per_step": 2,
            "group_size": 2,
            "micro_batch_size": 2,
            "ppo_epochs": 1,
            "beta": 0.04,
            "kl_estimator": "k3",
            "dr_grpo": False,
            "max_new_tokens": 6,
            "eval_every": 1,
            "save_every": 1,
            "sample_log_every": 1,
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    def _run(cmd: list[str]) -> None:
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Command failed: {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    py = sys.executable
    _run([py, "scripts/prepare_data.py", "--config", str(cfg_path)])
    assert (data_dir / "train.jsonl").exists()
    assert (data_dir / "val.jsonl").exists()
    assert (data_dir / "val_fast.jsonl").exists()

    _run([
        py, "scripts/evaluate.py",
        "--config", str(cfg_path),
        "--split", "val_fast",
        "--output-dir", str(out_root / "00_base_eval" / "eval"),
    ])
    assert (out_root / "00_base_eval" / "eval" / "summary.json").exists()

    _run([
        py, "scripts/train_sft.py",
        "--config", str(cfg_path),
        "--output-dir", str(out_root / "01_sft"),
    ])
    assert (out_root / "01_sft" / "merged").exists()
    assert (out_root / "01_sft" / "eval" / "summary.json").exists()

    _run([
        py, "scripts/build_dpo_pairs.py",
        "--config", str(cfg_path),
        "--model-path", str(out_root / "01_sft" / "merged"),
        "--num-samples", "2",
        "--max-prompts", "4",
        "--batch-size", "4",
    ])
    assert (data_dir / "dpo_pairs.jsonl").exists()

    _run([
        py, "scripts/train_dpo.py",
        "--config", str(cfg_path),
        "--model-path", str(out_root / "01_sft" / "merged"),
        "--output-dir", str(out_root / "02_dpo"),
    ])
    assert (out_root / "02_dpo" / "adapter").exists()
    assert (out_root / "02_dpo" / "eval" / "summary.json").exists()

    _run([
        py, "scripts/train_grpo.py",
        "--config", str(cfg_path),
        "--output-dir", str(out_root / "03_grpo_main"),
    ])
    assert (out_root / "03_grpo_main" / "metrics.jsonl").exists()
    assert (out_root / "03_grpo_main" / "eval" / "summary.json").exists()

    # Verify --resume-from fails loudly on a nonexistent checkpoint directory
    bad_res = subprocess.run(
        [
            py,
            "scripts/train_grpo.py",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_root / "03_grpo_main"),
            "--resume-from",
            str(tmp_path / "does_not_exist"),
            "--skip-eval",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_res.returncode != 0
    assert "FileNotFoundError" in bad_res.stderr

    # Verify --resume-from succeeds on the saved checkpoint and keeps steps monotonic
    _run([
        py,
        "scripts/train_grpo.py",
        "--config",
        str(cfg_path),
        "--output-dir",
        str(out_root / "03_grpo_main"),
        "--resume-from",
        str(out_root / "03_grpo_main" / "checkpoint"),
        "--skip-eval",
    ])
    rows = JSONLLogger(out_root / "03_grpo_main" / "metrics.jsonl").read_all()
    assert [r["step"] for r in rows] == [1]

    _run([
        py, "scripts/plot_results.py",
        "--outputs-dir", str(out_root),
        "--figures-dir", str(figs_dir),
        "--table-out", str(tmp_path / "results_table.md"),
    ])
    assert (figs_dir / "01_method_comparison.png").exists()
    assert (tmp_path / "results_table.md").exists()
