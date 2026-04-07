import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

from f1_1 import (
    MODES,
    ChessDataset,
    load_reward_model,
    tensor_to_numpy,
    to_jax_batch,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    go = None
    make_subplots = None
    PLOTLY_AVAILABLE = False

try:
    import wandb
except ImportError:
    wandb = None


TRUE_LABELS = ["A preferred", "B preferred"]
PRED_LABELS = ["Predict A", "Predict B"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one best model with the same dataset / label logic as f1_1.py "
            "and export an interactive F1 + reward dashboard."
        )
    )
    parser.add_argument("--mode", choices=list(MODES), required=True)
    parser.add_argument("--data-dir1", type=str, required=True)
    parser.add_argument("--data-dir2", type=str, required=True)
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to best_model.pkl or a directory containing best_model.pkl.",
    )
    parser.add_argument("--len-query", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--reward-reduction",
        choices=["auto", "mean", "sum", "last"],
        default="auto",
        help="How to aggregate per-step outputs from reward_model.get_reward. auto uses reward_model.config.train_type when available.",
    )
    parser.add_argument(
        "--apply-tanh",
        action="store_true",
        help="Optionally apply tanh after aggregation. Default is off.",
    )
    parser.add_argument("--bucket-count", type=int, default=8)
    parser.add_argument("--max-scatter-points", type=int, default=3000)
    parser.add_argument(
        "--backend",
        choices=["auto", "plotly", "matplotlib"],
        default="auto",
        help="Visualization backend. auto prefers plotly, then falls back to matplotlib.",
    )
    parser.add_argument("--use-wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb-project", type=str, default="chess_pref_test")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-run-name", type=str, default="")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output_data/f1_reward_dashboard",
    )
    return parser.parse_args()


def resolve_model_path(model_path):
    path = Path(model_path)
    if path.is_file():
        return path
    if path.is_dir():
        best_model = path / "best_model.pkl"
        if best_model.is_file():
            return best_model
        fallback_model = path / "model.pkl"
        if fallback_model.is_file():
            return fallback_model
    raise FileNotFoundError(
        f"Could not resolve model path from {model_path}. "
        "Pass a .pkl file or a directory containing best_model.pkl."
    )


def to_string_list(values, expected_len):
    if values is None:
        return [""] * expected_len
    if isinstance(values, np.ndarray):
        out = values.tolist()
    elif isinstance(values, (list, tuple)):
        out = list(values)
    else:
        out = [values]
    if len(out) == expected_len:
        return [str(v) for v in out]
    if len(out) == 1 and expected_len > 1:
        return [str(out[0])] * expected_len
    raise ValueError(f"Expected {expected_len} string values, got {len(out)}")


def softmax_prob_a(reward_a, reward_b):
    reward_a = np.asarray(reward_a, dtype=np.float64).reshape(-1)
    reward_b = np.asarray(reward_b, dtype=np.float64).reshape(-1)
    stacked = np.stack([reward_a, reward_b], axis=1)
    shifted = stacked - stacked.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs[:, 0]


def normalize_sequence_rewards(output):
    seq_rewards = output[0] if isinstance(output, tuple) else output
    seq_rewards = np.asarray(seq_rewards, dtype=np.float64)

    if seq_rewards.ndim == 1:
        seq_rewards = seq_rewards[:, None]
    elif seq_rewards.ndim == 3 and seq_rewards.shape[-1] == 1:
        seq_rewards = seq_rewards[..., 0]
    elif seq_rewards.ndim > 2:
        seq_rewards = seq_rewards.reshape(seq_rewards.shape[0], -1)

    if seq_rewards.ndim != 2:
        raise ValueError(f"Unsupported get_reward output shape: {seq_rewards.shape}")
    return seq_rewards


def reduce_sequence_rewards(seq_rewards, attn_mask, reduction, apply_tanh):
    seq_rewards = np.asarray(seq_rewards, dtype=np.float64)
    attn_mask = np.asarray(attn_mask, dtype=np.float64)
    valid_mask = attn_mask > 0
    reduced = []

    for rewards, mask in zip(seq_rewards, valid_mask):
        valid_rewards = rewards[mask]
        if len(valid_rewards) == 0:
            reduced.append(np.nan)
            continue

        if reduction == "mean":
            value = float(np.mean(valid_rewards))
        elif reduction == "sum":
            value = float(np.sum(valid_rewards))
        elif reduction == "last":
            value = float(valid_rewards[-1])
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")

        if apply_tanh:
            value = float(np.tanh(value))
        reduced.append(value)

    return np.asarray(reduced, dtype=np.float64)


def resolve_reward_reduction(reward_model, requested_reduction):
    if requested_reduction != "auto":
        return requested_reduction

    model_config = getattr(reward_model, "config", None)
    train_type = getattr(model_config, "train_type", None)
    if train_type in {"mean", "sum", "last"}:
        return str(train_type)
    return "mean"


def make_single_reward_input(batch_np, side):
    if side == "a":
        return {
            "observations": np.asarray(batch_np["observations"]),
            "actions": np.asarray(batch_np["actions"]),
            "timestep": np.asarray(batch_np["timestep_1"]),
            "attn_mask": np.asarray(batch_np["attn_mask"]),
        }
    if side == "b":
        return {
            "observations": np.asarray(batch_np["observations_2"]),
            "actions": np.asarray(batch_np["actions_2"]),
            "timestep": np.asarray(batch_np["timestep_2"]),
            "attn_mask": np.asarray(batch_np["attn_mask_2"]),
        }
    raise ValueError(f"Unsupported side: {side}")


def get_pair_rewards_from_get_reward(reward_model, batch_np, reduction, apply_tanh):
    batch_a = make_single_reward_input(batch_np, side="a")
    batch_b = make_single_reward_input(batch_np, side="b")

    reward_seq_a = normalize_sequence_rewards(reward_model.get_reward(to_jax_batch(batch_a)))
    reward_seq_b = normalize_sequence_rewards(reward_model.get_reward(to_jax_batch(batch_b)))

    reward_a = reduce_sequence_rewards(
        reward_seq_a,
        attn_mask=batch_a["attn_mask"],
        reduction=reduction,
        apply_tanh=apply_tanh,
    )
    reward_b = reduce_sequence_rewards(
        reward_seq_b,
        attn_mask=batch_b["attn_mask"],
        reduction=reduction,
        apply_tanh=apply_tanh,
    )
    return reward_a, reward_b


def build_detail_frame(reward_model, dataset, batch_size, reward_reduction, apply_tanh):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    rows = []
    total_count = 0
    valid_count = 0
    pair_index = 0

    for batch in loader:
        batch_np = tensor_to_numpy(batch)
        reward_a, reward_b = get_pair_rewards_from_get_reward(
            reward_model=reward_model,
            batch_np=batch_np,
            reduction=reward_reduction,
            apply_tanh=apply_tanh,
        )

        reward_a = np.asarray(reward_a, dtype=np.float64).reshape(-1)
        reward_b = np.asarray(reward_b, dtype=np.float64).reshape(-1)
        labels = np.asarray(batch_np["labels"], dtype=np.float64)
        prob_a = np.asarray(batch_np["prob_a"], dtype=np.float64).reshape(-1)
        prob_b = np.asarray(batch_np["prob_b"], dtype=np.float64).reshape(-1)
        prob_gap = np.asarray(batch_np["prob_gap"], dtype=np.float64).reshape(-1)

        batch_size_now = labels.shape[0]
        file_a = to_string_list(batch_np.get("file_a"), batch_size_now)
        file_b = to_string_list(batch_np.get("file_b"), batch_size_now)

        target_label = np.argmax(labels, axis=1)
        pred_label = np.where(reward_a > reward_b, 0, 1)
        pred_prob_a = softmax_prob_a(reward_a, reward_b)
        pred_confidence = np.maximum(pred_prob_a, 1.0 - pred_prob_a)
        valid_mask = ~np.isclose(labels[:, 0], labels[:, 1])

        total_count += batch_size_now
        valid_count += int(np.sum(valid_mask))

        for idx in range(batch_size_now):
            if not valid_mask[idx]:
                pair_index += 1
                continue

            target = int(target_label[idx])
            pred = int(pred_label[idx])
            chosen_reward = float(reward_a[idx] if target == 0 else reward_b[idx])
            rejected_reward = float(reward_b[idx] if target == 0 else reward_a[idx])
            reward_margin = chosen_reward - rejected_reward

            rows.append(
                {
                    "pair_index": pair_index,
                    "mode": dataset.mode,
                    "file_a": file_a[idx],
                    "file_b": file_b[idx],
                    "file_a_name": Path(file_a[idx]).name,
                    "file_b_name": Path(file_b[idx]).name,
                    "prob_a": float(prob_a[idx]),
                    "prob_b": float(prob_b[idx]),
                    "prob_gap": float(prob_gap[idx]),
                    "abs_prob_gap": float(abs(prob_gap[idx])),
                    "target_label": target,
                    "target_name": TRUE_LABELS[target],
                    "pred_label": pred,
                    "pred_name": PRED_LABELS[pred],
                    "correct": bool(pred == target),
                    "correct_int": int(pred == target),
                    "reward_a": float(reward_a[idx]),
                    "reward_b": float(reward_b[idx]),
                    "pred_prob_a": float(pred_prob_a[idx]),
                    "pred_confidence": float(pred_confidence[idx]),
                    "chosen_reward": chosen_reward,
                    "rejected_reward": rejected_reward,
                    "reward_margin": float(reward_margin),
                    "reward_reduction": reward_reduction,
                    "reward_apply_tanh": bool(apply_tanh),
                }
            )
            pair_index += 1

    detail_df = pd.DataFrame(rows)
    return detail_df, total_count, valid_count


def build_summary(detail_df, total_count, valid_count):
    if detail_df.empty:
        return {
            "total_count": int(total_count),
            "valid_count": int(valid_count),
            "tie_count": int(total_count - valid_count),
            "accuracy": np.nan,
            "f1_score": np.nan,
            "pred_a_rate": np.nan,
            "mean_pred_confidence": np.nan,
            "mean_prob_gap": np.nan,
            "mean_abs_prob_gap": np.nan,
            "mean_chosen_reward": np.nan,
            "mean_rejected_reward": np.nan,
            "mean_reward_margin": np.nan,
            "median_reward_margin": np.nan,
        }

    return {
        "total_count": int(total_count),
        "valid_count": int(valid_count),
        "tie_count": int(total_count - valid_count),
        "accuracy": float(detail_df["correct_int"].mean()),
        "f1_score": float(
            f1_score(
                detail_df["target_label"],
                detail_df["pred_label"],
                average="macro",
                zero_division=0,
            )
        ),
        "pred_a_rate": float((detail_df["pred_label"] == 0).mean()),
        "mean_pred_confidence": float(detail_df["pred_confidence"].mean()),
        "mean_prob_gap": float(detail_df["prob_gap"].mean()),
        "mean_abs_prob_gap": float(detail_df["abs_prob_gap"].mean()),
        "mean_chosen_reward": float(detail_df["chosen_reward"].mean()),
        "mean_rejected_reward": float(detail_df["rejected_reward"].mean()),
        "mean_reward_margin": float(detail_df["reward_margin"].mean()),
        "median_reward_margin": float(detail_df["reward_margin"].median()),
    }


def build_bucket_frame(detail_df, bucket_count):
    if detail_df.empty:
        return pd.DataFrame(
            columns=["bucket_label", "count", "accuracy", "f1_score", "mean_reward_margin"]
        )

    work_df = detail_df.copy()
    unique_gap = work_df["abs_prob_gap"].nunique()
    q = max(1, min(int(bucket_count), int(unique_gap)))

    if q == 1:
        work_df["bucket_label"] = "all"
    else:
        buckets = pd.qcut(work_df["abs_prob_gap"], q=q, duplicates="drop")
        work_df["bucket_label"] = [
            f"{interval.left:.3f} - {interval.right:.3f}" for interval in buckets
        ]

    rows = []
    for bucket_label, bucket_df in work_df.groupby("bucket_label", sort=False):
        rows.append(
            {
                "bucket_label": bucket_label,
                "count": int(len(bucket_df)),
                "accuracy": float(bucket_df["correct_int"].mean()),
                "f1_score": float(
                    f1_score(
                        bucket_df["target_label"],
                        bucket_df["pred_label"],
                        average="macro",
                        zero_division=0,
                    )
                ),
                "mean_reward_margin": float(bucket_df["reward_margin"].mean()),
                "mean_abs_prob_gap": float(bucket_df["abs_prob_gap"].mean()),
            }
        )

    bucket_df = pd.DataFrame(rows)
    if not bucket_df.empty:
        bucket_df = bucket_df.sort_values("mean_abs_prob_gap").reset_index(drop=True)
    return bucket_df


def sample_for_scatter(detail_df, max_points):
    if len(detail_df) <= max_points:
        return detail_df.copy()
    return detail_df.sample(max_points, random_state=42).sort_values("pair_index")


def format_metric(value):
    if pd.isna(value):
        return "nan"
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}"
    return f"{float(value):.4f}"


def build_summary_table(summary, mode, model_path, data_dir1, data_dir2, reward_reduction, apply_tanh):
    metrics = [
        ("mode", mode),
        ("model_path", str(model_path)),
        ("data_dir1", str(data_dir1)),
        ("data_dir2", str(data_dir2)),
        ("reward_source", "reward_model.get_reward"),
        ("reward_reduction", reward_reduction),
        ("reward_apply_tanh", str(bool(apply_tanh))),
        ("total_count", format_metric(summary["total_count"])),
        ("valid_count", format_metric(summary["valid_count"])),
        ("tie_count", format_metric(summary["tie_count"])),
        ("accuracy", format_metric(summary["accuracy"])),
        ("f1_score", format_metric(summary["f1_score"])),
        ("pred_a_rate", format_metric(summary["pred_a_rate"])),
        ("mean_pred_confidence", format_metric(summary["mean_pred_confidence"])),
        ("mean_prob_gap", format_metric(summary["mean_prob_gap"])),
        ("mean_abs_prob_gap", format_metric(summary["mean_abs_prob_gap"])),
        ("mean_chosen_reward", format_metric(summary["mean_chosen_reward"])),
        ("mean_rejected_reward", format_metric(summary["mean_rejected_reward"])),
        ("mean_reward_margin", format_metric(summary["mean_reward_margin"])),
        ("median_reward_margin", format_metric(summary["median_reward_margin"])),
    ]
    return pd.DataFrame(metrics, columns=["metric", "value"])


def build_dashboard_figure(
    detail_df,
    bucket_df,
    summary_df,
    summary,
    mode,
    model_path,
    max_scatter_points,
):
    if not PLOTLY_AVAILABLE:
        raise ImportError("plotly is not installed, so plotly dashboard output is unavailable.")

    fig = make_subplots(
        rows=4,
        cols=2,
        specs=[
            [{"type": "table", "colspan": 2}, None],
            [{"type": "heatmap"}, {"type": "histogram"}],
            [{"type": "scatter"}, {"type": "bar"}],
            [{"type": "box"}, {"type": "scatter"}],
        ],
        subplot_titles=(
            "Summary",
            "Confusion Matrix",
            "Reward Margin by Correctness",
            "Prob Gap vs Reward Margin",
            "Accuracy / F1 by Abs Prob Gap Bucket",
            "Chosen vs Rejected Reward",
            "Sorted Reward Margins",
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.08,
        row_heights=[0.22, 0.26, 0.26, 0.26],
    )

    fig.add_trace(
        go.Table(
            header=dict(values=["Metric", "Value"], fill_color="#1f2937", font=dict(color="white")),
            cells=dict(
                values=[summary_df["metric"], summary_df["value"]],
                fill_color=[["#f8fafc", "#ffffff"] * ((len(summary_df) + 1) // 2)],
                align="left",
            ),
        ),
        row=1,
        col=1,
    )

    cm = confusion_matrix(
        detail_df["target_label"],
        detail_df["pred_label"],
        labels=[0, 1],
    )
    heatmap_text = [[str(cm[i, j]) for j in range(cm.shape[1])] for i in range(cm.shape[0])]
    fig.add_trace(
        go.Heatmap(
            z=cm,
            x=PRED_LABELS,
            y=TRUE_LABELS,
            text=heatmap_text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        ),
        row=2,
        col=1,
    )

    for correct_value, name, color in [
        (True, "correct", "#2ca02c"),
        (False, "incorrect", "#d62728"),
    ]:
        subset = detail_df[detail_df["correct"] == correct_value]
        if subset.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=subset["reward_margin"],
                name=name,
                marker_color=color,
                opacity=0.65,
                nbinsx=40,
                legendgroup=name,
            ),
            row=2,
            col=2,
        )

    scatter_df = sample_for_scatter(detail_df, max_scatter_points)
    for correct_value, name, color in [
        (True, "correct", "#1f77b4"),
        (False, "incorrect", "#ff7f0e"),
    ]:
        subset = scatter_df[scatter_df["correct"] == correct_value]
        if subset.empty:
            continue
        hover_text = [
            (
                f"pair={row.pair_index}<br>"
                f"file_a={row.file_a_name}<br>"
                f"file_b={row.file_b_name}<br>"
                f"reward_margin={row.reward_margin:.4f}<br>"
                f"prob_gap={row.prob_gap:.4f}"
            )
            for row in subset.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scatter(
                x=subset["prob_gap"],
                y=subset["reward_margin"],
                mode="markers",
                name=f"scatter_{name}",
                marker=dict(color=color, size=7, opacity=0.6),
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                legendgroup=name,
                showlegend=False,
            ),
            row=3,
            col=1,
        )

    if not bucket_df.empty:
        fig.add_trace(
            go.Bar(
                x=bucket_df["bucket_label"],
                y=bucket_df["accuracy"],
                name="accuracy",
                marker_color="#4c78a8",
                text=[f"n={count}" for count in bucket_df["count"]],
                textposition="outside",
            ),
            row=3,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=bucket_df["bucket_label"],
                y=bucket_df["f1_score"],
                name="f1_score",
                mode="lines+markers",
                marker=dict(color="#f58518", size=8),
                line=dict(color="#f58518", width=2),
            ),
            row=3,
            col=2,
        )

    fig.add_trace(
        go.Box(
            y=detail_df["chosen_reward"],
            name="chosen_reward",
            marker_color="#2ca02c",
            boxmean=True,
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Box(
            y=detail_df["rejected_reward"],
            name="rejected_reward",
            marker_color="#d62728",
            boxmean=True,
        ),
        row=4,
        col=1,
    )

    sorted_df = detail_df.sort_values("reward_margin", ascending=False).reset_index(drop=True)
    fig.add_trace(
        go.Scatter(
            x=np.arange(1, len(sorted_df) + 1),
            y=sorted_df["reward_margin"],
            mode="lines",
            name="sorted_reward_margin",
            line=dict(color="#6f4c9b", width=2),
            showlegend=False,
        ),
        row=4,
        col=2,
    )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="#6b7280",
        row=4,
        col=2,
    )

    fig.update_layout(
        title=(
            f"F1 / Reward Dashboard: {mode} | "
            f"f1={summary['f1_score']:.4f} | "
            f"mean_margin={summary['mean_reward_margin']:.4f} | "
            f"model={Path(model_path).parent.name}"
        ),
        barmode="overlay",
        template="plotly_white",
        height=1500,
        width=1400,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )

    fig.update_xaxes(title_text="Predicted label", row=2, col=1)
    fig.update_yaxes(title_text="True label", row=2, col=1)
    fig.update_xaxes(title_text="Reward margin", row=2, col=2)
    fig.update_yaxes(title_text="Count", row=2, col=2)
    fig.update_xaxes(title_text="Dataset prob gap (prob_a - prob_b)", row=3, col=1)
    fig.update_yaxes(title_text="Chosen - rejected reward", row=3, col=1)
    fig.update_xaxes(title_text="Abs prob gap quantile bucket", row=3, col=2)
    fig.update_yaxes(title_text="Score", range=[0.0, 1.05], row=3, col=2)
    fig.update_yaxes(title_text="Reward", row=4, col=1)
    fig.update_xaxes(title_text="Sorted pair index", row=4, col=2)
    fig.update_yaxes(title_text="Reward margin", row=4, col=2)
    return fig


def build_summary_text(summary_df):
    return "\n".join(
        f"{metric}: {value}" for metric, value in zip(summary_df["metric"], summary_df["value"])
    )


def save_matplotlib_dashboard(
    detail_df,
    bucket_df,
    summary_df,
    summary,
    mode,
    model_path,
    output_path,
    max_scatter_points,
):
    fig = plt.figure(figsize=(16, 18))
    grid = fig.add_gridspec(4, 2, height_ratios=[0.9, 1.0, 1.0, 1.0], hspace=0.35, wspace=0.25)

    ax_summary = fig.add_subplot(grid[0, :])
    ax_summary.axis("off")
    ax_summary.set_title(
        (
            f"F1 / Reward Dashboard: {mode} | "
            f"f1={summary['f1_score']:.4f} | "
            f"mean_margin={summary['mean_reward_margin']:.4f} | "
            f"model={Path(model_path).parent.name}"
        ),
        fontsize=14,
        pad=12,
    )
    ax_summary.text(
        0.01,
        0.98,
        build_summary_text(summary_df),
        va="top",
        ha="left",
        family="monospace",
        fontsize=10,
    )

    ax_cm = fig.add_subplot(grid[1, 0])
    cm = confusion_matrix(detail_df["target_label"], detail_df["pred_label"], labels=[0, 1])
    image = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_title("Confusion Matrix")
    ax_cm.set_xticks([0, 1], labels=PRED_LABELS)
    ax_cm.set_yticks([0, 1], labels=TRUE_LABELS)
    ax_cm.set_xlabel("Predicted label")
    ax_cm.set_ylabel("True label")
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax_cm.text(col, row, str(cm[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax_cm, fraction=0.046, pad=0.04)

    ax_hist = fig.add_subplot(grid[1, 1])
    correct_margin = detail_df.loc[detail_df["correct"], "reward_margin"]
    incorrect_margin = detail_df.loc[~detail_df["correct"], "reward_margin"]
    if len(correct_margin) > 0:
        ax_hist.hist(correct_margin, bins=40, alpha=0.65, label="correct", color="#2ca02c")
    if len(incorrect_margin) > 0:
        ax_hist.hist(incorrect_margin, bins=40, alpha=0.65, label="incorrect", color="#d62728")
    ax_hist.set_title("Reward Margin by Correctness")
    ax_hist.set_xlabel("Reward margin")
    ax_hist.set_ylabel("Count")
    ax_hist.legend()

    ax_scatter = fig.add_subplot(grid[2, 0])
    scatter_df = sample_for_scatter(detail_df, max_scatter_points)
    for correct_value, color, label in [
        (True, "#1f77b4", "correct"),
        (False, "#ff7f0e", "incorrect"),
    ]:
        subset = scatter_df[scatter_df["correct"] == correct_value]
        if subset.empty:
            continue
        ax_scatter.scatter(
            subset["prob_gap"],
            subset["reward_margin"],
            s=18,
            alpha=0.6,
            color=color,
            label=label,
        )
    ax_scatter.set_title("Prob Gap vs Reward Margin")
    ax_scatter.set_xlabel("Dataset prob gap (prob_a - prob_b)")
    ax_scatter.set_ylabel("Chosen - rejected reward")
    ax_scatter.legend()

    ax_bucket = fig.add_subplot(grid[2, 1])
    if not bucket_df.empty:
        x = np.arange(len(bucket_df))
        ax_bucket.bar(x, bucket_df["accuracy"], color="#4c78a8", alpha=0.8, label="accuracy")
        ax_bucket.plot(x, bucket_df["f1_score"], color="#f58518", marker="o", linewidth=2, label="f1_score")
        ax_bucket.set_xticks(x, labels=bucket_df["bucket_label"], rotation=35, ha="right")
        ax_bucket.set_ylim(0.0, 1.05)
        for idx, count in enumerate(bucket_df["count"]):
            ax_bucket.text(idx, min(1.03, float(bucket_df["accuracy"].iloc[idx]) + 0.03), f"n={count}", ha="center", fontsize=8)
    ax_bucket.set_title("Accuracy / F1 by Abs Prob Gap Bucket")
    ax_bucket.set_xlabel("Abs prob gap quantile bucket")
    ax_bucket.set_ylabel("Score")
    ax_bucket.legend()

    ax_box = fig.add_subplot(grid[3, 0])
    ax_box.boxplot(
        [detail_df["chosen_reward"], detail_df["rejected_reward"]],
        labels=["chosen_reward", "rejected_reward"],
        patch_artist=True,
        boxprops=dict(facecolor="#dbeafe"),
        medianprops=dict(color="#111827", linewidth=1.5),
    )
    ax_box.set_title("Chosen vs Rejected Reward")
    ax_box.set_ylabel("Reward")

    ax_sorted = fig.add_subplot(grid[3, 1])
    sorted_df = detail_df.sort_values("reward_margin", ascending=False).reset_index(drop=True)
    ax_sorted.plot(np.arange(1, len(sorted_df) + 1), sorted_df["reward_margin"], color="#6f4c9b", linewidth=1.8)
    ax_sorted.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax_sorted.set_title("Sorted Reward Margins")
    ax_sorted.set_xlabel("Sorted pair index")
    ax_sorted.set_ylabel("Reward margin")

    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_outputs(output_dir, detail_df, bucket_df, summary, summary_df, mode, model_path, backend, max_scatter_points):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    details_csv_path = output_root / "pair_details.csv"
    bucket_csv_path = output_root / "gap_buckets.csv"
    summary_json_path = output_root / "summary.json"
    dashboard_html_path = output_root / "dashboard.html"
    dashboard_png_path = output_root / "dashboard.png"

    detail_df.to_csv(details_csv_path, index=False)
    bucket_df.to_csv(bucket_csv_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    artifact_paths = {
        "details_csv_path": str(details_csv_path),
        "bucket_csv_path": str(bucket_csv_path),
        "summary_json_path": str(summary_json_path),
        "dashboard_html_path": "",
        "dashboard_png_path": "",
    }

    if backend == "plotly":
        fig = build_dashboard_figure(
            detail_df=detail_df,
            bucket_df=bucket_df,
            summary_df=summary_df,
            summary=summary,
            mode=mode,
            model_path=model_path,
            max_scatter_points=max_scatter_points,
        )
        fig.write_html(str(dashboard_html_path), include_plotlyjs="cdn")
        artifact_paths["dashboard_html_path"] = str(dashboard_html_path)
    elif backend == "matplotlib":
        save_matplotlib_dashboard(
            detail_df=detail_df,
            bucket_df=bucket_df,
            summary_df=summary_df,
            summary=summary,
            mode=mode,
            model_path=model_path,
            output_path=dashboard_png_path,
            max_scatter_points=max_scatter_points,
        )
        artifact_paths["dashboard_png_path"] = str(dashboard_png_path)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    return artifact_paths


def maybe_init_wandb(args, resolved_model_path, reward_reduction, backend):
    if not args.use_wandb:
        return None
    if wandb is None:
        raise ImportError("wandb is not installed but --use-wandb was requested.")

    run_name = args.wandb_run_name or f"{args.mode}_{resolved_model_path.parent.name}"
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        name=run_name,
        config={
            "mode": args.mode,
            "model_path": str(resolved_model_path),
            "data_dir1": args.data_dir1,
            "data_dir2": args.data_dir2,
            "len_query": args.len_query,
            "batch_size": args.batch_size,
            "reward_source": "reward_model.get_reward",
            "reward_reduction": reward_reduction,
            "reward_apply_tanh": args.apply_tanh,
            "backend": backend,
        },
        reinit=True,
    )


def maybe_log_wandb(run, summary, summary_df, bucket_df, artifact_paths):
    if run is None:
        return

    numeric_metrics = {}
    for key, value in summary.items():
        if pd.notna(value):
            numeric_metrics[f"eval/{key}"] = float(value)
    run.log(numeric_metrics)
    run.log({"eval/summary_table": wandb.Table(dataframe=summary_df)})
    if not bucket_df.empty:
        run.log({"eval/gap_bucket_table": wandb.Table(dataframe=bucket_df)})

    dashboard_png_path = artifact_paths.get("dashboard_png_path")
    if dashboard_png_path:
        run.log({"eval/dashboard_png": wandb.Image(dashboard_png_path)})

    artifact = wandb.Artifact(
        name=f"f1_reward_dashboard_{run.id}",
        type="evaluation",
    )
    for key in [
        "details_csv_path",
        "bucket_csv_path",
        "summary_json_path",
        "dashboard_html_path",
        "dashboard_png_path",
    ]:
        path = artifact_paths.get(key)
        if path:
            artifact.add_file(path)
    run.log_artifact(artifact)


def print_summary(summary, artifact_paths):
    print(
        "[DONE] "
        f"valid_count={summary['valid_count']} "
        f"tie_count={summary['tie_count']} "
        f"accuracy={summary['accuracy']:.4f} "
        f"f1_score={summary['f1_score']:.4f} "
        f"mean_reward_margin={summary['mean_reward_margin']:.4f}"
    )
    if artifact_paths["dashboard_html_path"]:
        print(f"dashboard_html={artifact_paths['dashboard_html_path']}")
    if artifact_paths["dashboard_png_path"]:
        print(f"dashboard_png={artifact_paths['dashboard_png_path']}")
    print(f"pair_details_csv={artifact_paths['details_csv_path']}")
    print(f"gap_buckets_csv={artifact_paths['bucket_csv_path']}")
    print(f"summary_json={artifact_paths['summary_json_path']}")


def main():
    args = parse_args()
    resolved_model_path = resolve_model_path(args.model_path)

    dataset = ChessDataset(
        args.data_dir1,
        args.data_dir2,
        mode=args.mode,
        len_query=args.len_query,
    )
    reward_model = load_reward_model(resolved_model_path)
    reward_reduction = resolve_reward_reduction(reward_model, args.reward_reduction)

    backend = args.backend
    if backend == "auto":
        backend = "plotly" if PLOTLY_AVAILABLE else "matplotlib"

    run = maybe_init_wandb(args, resolved_model_path, reward_reduction, backend)
    detail_df, total_count, valid_count = build_detail_frame(
        reward_model=reward_model,
        dataset=dataset,
        batch_size=args.batch_size,
        reward_reduction=reward_reduction,
        apply_tanh=args.apply_tanh,
    )
    summary = build_summary(detail_df, total_count=total_count, valid_count=valid_count)
    bucket_df = build_bucket_frame(detail_df, bucket_count=args.bucket_count)
    summary_df = build_summary_table(
        summary=summary,
        mode=args.mode,
        model_path=resolved_model_path,
        data_dir1=args.data_dir1,
        data_dir2=args.data_dir2,
        reward_reduction=reward_reduction,
        apply_tanh=args.apply_tanh,
    )
    artifact_paths = save_outputs(
        output_dir=args.output_dir,
        detail_df=detail_df,
        bucket_df=bucket_df,
        summary=summary,
        summary_df=summary_df,
        mode=args.mode,
        model_path=resolved_model_path,
        backend=backend,
        max_scatter_points=args.max_scatter_points,
    )
    maybe_log_wandb(run, summary, summary_df, bucket_df, artifact_paths)
    if run is not None:
        run.finish()
    print_summary(summary, artifact_paths)


if __name__ == "__main__":
    main()
