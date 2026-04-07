import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reward_per_file_common import (
    collect_single,
    load_reward_model,
    reduce_sequence_rewards,
    resolve_model_path,
    to_jax_batch,
)

try:
    import wandb
except ImportError:
    wandb = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate reward_model.get_reward on policy candidates and compute "
            "rank==1 vs rank>1 F1 using the best threshold on reward scores."
        )
    )
    parser.add_argument("--mode", choices=["beginner", "intermediate", "expert"], required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--len-query", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--reward-reduction",
        choices=["auto", "mean", "sum", "last"],
        default="auto",
    )
    parser.add_argument("--apply-tanh", action="store_true")
    parser.add_argument("--top-k-ranks", type=int, default=5)
    parser.add_argument("--max-files", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--max-rows", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--use-wandb", action="store_true", default=True)
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb-project", type=str, default="chess_pref_test")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-run-name", type=str, default="")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output_data/rank1_f1_dashboard",
    )
    return parser.parse_args()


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


def resolve_reward_reduction(reward_model, requested_reduction):
    if requested_reduction != "auto":
        return requested_reduction
    model_config = getattr(reward_model, "config", None)
    train_type = getattr(model_config, "train_type", None)
    if train_type in {"mean", "sum", "last"}:
        return str(train_type)
    return "mean"


def iter_policy_rows(data_dir, max_files=0, max_rows=0):
    data_path = Path(data_dir)
    csv_files = sorted(data_path.glob("*.csv"))
    if max_files and max_files > 0:
        csv_files = csv_files[:max_files]

    yielded = 0
    for csv_path in csv_files:
        df = pd.read_csv(
            csv_path,
            usecols=lambda c: c in {"game_id", "ply", "prefix", "move", "rank", "prob"},
        )
        for row_idx, row in df.iterrows():
            move = row.get("move")
            rank = row.get("rank")
            if pd.isna(move) or pd.isna(rank):
                continue
            yield {
                "file_path": str(csv_path),
                "file_name": csv_path.name,
                "row_index": int(row_idx),
                "game_id": str(row.get("game_id", "")),
                "ply": int(row["ply"]) if not pd.isna(row.get("ply")) else -1,
                "prefix": "" if pd.isna(row.get("prefix")) else str(row.get("prefix")),
                "move": str(move),
                "rank": int(rank),
                "prob": float(row["prob"]) if not pd.isna(row.get("prob")) else np.nan,
            }
            yielded += 1
            if max_rows and yielded >= max_rows:
                return


def build_example_from_policy_row(row, len_query):
    row_df = pd.DataFrame(
        [
            {
                "prefix": row["prefix"],
                "last_move": row["move"],
            }
        ]
    )
    return collect_single(row_df, len_query)


def stack_examples(examples):
    return {
        "observations": np.stack([example["observations"] for example in examples], axis=0),
        "actions": np.stack([example["actions"] for example in examples], axis=0),
        "timestep": np.stack([example["timestep"] for example in examples], axis=0),
        "attn_mask": np.stack([example["attn_mask"] for example in examples], axis=0),
    }


def score_batch(reward_model, batch_np, reward_reduction, apply_tanh):
    output = reward_model.get_reward(to_jax_batch(batch_np))
    seq_rewards = normalize_sequence_rewards(output)
    return reduce_sequence_rewards(
        seq_rewards,
        batch_np["attn_mask"],
        reduction=reward_reduction,
    ) if not apply_tanh else np.tanh(
        reduce_sequence_rewards(
            seq_rewards,
            batch_np["attn_mask"],
            reduction=reward_reduction,
        )
    )


def evaluate_rank1_dataset(reward_model, data_dir, len_query, batch_size, reward_reduction, apply_tanh, max_files, max_rows):
    examples = []
    metas = []
    rows = []

    def flush():
        nonlocal examples, metas, rows
        if not examples:
            return
        batch_np = stack_examples(examples)
        scores = score_batch(
            reward_model=reward_model,
            batch_np=batch_np,
            reward_reduction=reward_reduction,
            apply_tanh=apply_tanh,
        )
        for meta, score in zip(metas, scores):
            label = int(meta["rank"] == 1)
            rows.append(
                {
                    **meta,
                    "label": label,
                    "label_name": "rank1" if label == 1 else "rank_gt1",
                    "score": float(score),
                }
            )
        examples = []
        metas = []

    for meta in iter_policy_rows(data_dir, max_files=max_files, max_rows=max_rows):
        example = build_example_from_policy_row(meta, len_query=len_query)
        examples.append(example)
        metas.append(meta)
        if len(examples) >= batch_size:
            flush()

    flush()
    return pd.DataFrame(rows)


def find_best_threshold(labels, scores):
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    precision, recall, thresholds = precision_recall_curve(labels, scores)

    if len(thresholds) == 0:
        threshold = float(scores[0]) if len(scores) > 0 else np.nan
        preds = np.ones_like(labels)
        return threshold, preds

    f1_values = (2 * precision[:-1] * recall[:-1]) / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best_idx = int(np.nanargmax(f1_values))
    best_threshold = float(thresholds[best_idx])
    preds = (scores >= best_threshold).astype(np.int32)
    return best_threshold, preds


def build_summary(detail_df):
    if detail_df.empty:
        return {
            "count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "best_threshold": np.nan,
            "f1_score": np.nan,
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "average_precision": np.nan,
            "roc_auc": np.nan,
            "mean_rank1_score": np.nan,
            "mean_other_score": np.nan,
        }

    labels = detail_df["label"].to_numpy(dtype=np.int32)
    scores = detail_df["score"].to_numpy(dtype=np.float64)
    best_threshold, preds = find_best_threshold(labels, scores)

    roc_auc = np.nan
    if len(np.unique(labels)) > 1:
        roc_auc = float(roc_auc_score(labels, scores))

    return {
        "count": int(len(detail_df)),
        "positive_count": int(np.sum(labels == 1)),
        "negative_count": int(np.sum(labels == 0)),
        "best_threshold": float(best_threshold),
        "f1_score": float(f1_score(labels, preds, zero_division=0)),
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": roc_auc,
        "mean_rank1_score": float(detail_df.loc[detail_df["label"] == 1, "score"].mean()),
        "mean_other_score": float(detail_df.loc[detail_df["label"] == 0, "score"].mean()),
    }


def build_rank_group_frame(detail_df, top_k_ranks):
    if detail_df.empty:
        return pd.DataFrame(columns=["rank_group", "count", "mean_score", "median_score"])

    rank_group = []
    for rank in detail_df["rank"]:
        if rank <= top_k_ranks:
            rank_group.append(str(int(rank)))
        else:
            rank_group.append(f"{top_k_ranks + 1}+")

    work_df = detail_df.copy()
    work_df["rank_group"] = rank_group
    rank_order = [str(i) for i in range(1, top_k_ranks + 1)] + [f"{top_k_ranks + 1}+"]
    work_df["rank_group"] = pd.Categorical(work_df["rank_group"], categories=rank_order, ordered=True)

    summary_df = (
        work_df.groupby("rank_group", observed=False)
        .agg(
            count=("score", "size"),
            mean_score=("score", "mean"),
            median_score=("score", "median"),
        )
        .reset_index()
    )
    return summary_df


def build_summary_table(summary, args, resolved_model_path, reward_reduction):
    rows = [
        ("mode", args.mode),
        ("data_dir", args.data_dir),
        ("model_path", str(resolved_model_path)),
        ("reward_source", "reward_model.get_reward"),
        ("reward_reduction", reward_reduction),
        ("reward_apply_tanh", str(bool(args.apply_tanh))),
    ]
    rows.extend((key, str(value) if isinstance(value, str) else f"{value:.6f}" if pd.notna(value) and not isinstance(value, (int, np.integer)) else str(value)) for key, value in summary.items())
    return pd.DataFrame(rows, columns=["metric", "value"])


def save_dashboard(detail_df, summary, rank_group_df, output_path):
    labels = detail_df["label"].to_numpy(dtype=np.int32)
    scores = detail_df["score"].to_numpy(dtype=np.float64)
    threshold = summary["best_threshold"]
    preds = (scores >= threshold).astype(np.int32)

    fig = plt.figure(figsize=(16, 18))
    grid = fig.add_gridspec(4, 2, height_ratios=[0.9, 1.0, 1.0, 1.0], hspace=0.35, wspace=0.25)

    ax_summary = fig.add_subplot(grid[0, :])
    ax_summary.axis("off")
    summary_text = "\n".join(
        [
            f"count: {summary['count']}",
            f"positive_count: {summary['positive_count']}",
            f"negative_count: {summary['negative_count']}",
            f"best_threshold: {summary['best_threshold']:.6f}",
            f"f1_score: {summary['f1_score']:.6f}",
            f"accuracy: {summary['accuracy']:.6f}",
            f"precision: {summary['precision']:.6f}",
            f"recall: {summary['recall']:.6f}",
            f"average_precision: {summary['average_precision']:.6f}",
            f"roc_auc: {summary['roc_auc']:.6f}" if pd.notna(summary["roc_auc"]) else "roc_auc: nan",
            f"mean_rank1_score: {summary['mean_rank1_score']:.6f}",
            f"mean_other_score: {summary['mean_other_score']:.6f}",
        ]
    )
    ax_summary.set_title("Rank1 vs Rank>1 Reward Dashboard", fontsize=14, pad=12)
    ax_summary.text(0.01, 0.98, summary_text, va="top", ha="left", family="monospace", fontsize=10)

    ax_hist = fig.add_subplot(grid[1, 0])
    ax_hist.hist(detail_df.loc[detail_df["label"] == 1, "score"], bins=50, alpha=0.65, label="rank1", color="#2ca02c")
    ax_hist.hist(detail_df.loc[detail_df["label"] == 0, "score"], bins=50, alpha=0.65, label="rank_gt1", color="#d62728")
    ax_hist.axvline(threshold, color="#111827", linestyle="--", linewidth=1.5, label=f"thr={threshold:.4f}")
    ax_hist.set_title("Reward Score Distribution")
    ax_hist.set_xlabel("Reward score")
    ax_hist.set_ylabel("Count")
    ax_hist.legend()

    ax_pr = fig.add_subplot(grid[1, 1])
    precision, recall, _ = precision_recall_curve(labels, scores)
    ax_pr.plot(recall, precision, color="#1f77b4", linewidth=2)
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.05)

    ax_cm = fig.add_subplot(grid[2, 0])
    cm = confusion_matrix(labels, preds, labels=[1, 0])
    image = ax_cm.imshow(cm, cmap="Blues")
    ax_cm.set_title("Confusion Matrix @ Best Threshold")
    ax_cm.set_xticks([0, 1], labels=["pred_rank1", "pred_rank_gt1"])
    ax_cm.set_yticks([0, 1], labels=["true_rank1", "true_rank_gt1"])
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax_cm.text(col, row, str(cm[row, col]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax_cm, fraction=0.046, pad=0.04)

    ax_roc = fig.add_subplot(grid[2, 1])
    if len(np.unique(labels)) > 1:
        fpr, tpr, _ = roc_curve(labels, scores)
        ax_roc.plot(fpr, tpr, color="#ff7f0e", linewidth=2, label=f"auc={summary['roc_auc']:.4f}")
        ax_roc.plot([0, 1], [0, 1], color="#6b7280", linestyle="--", linewidth=1)
        ax_roc.legend()
    ax_roc.set_title("ROC Curve")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.05)

    ax_box = fig.add_subplot(grid[3, 0])
    ax_box.boxplot(
        [
            detail_df.loc[detail_df["label"] == 1, "score"],
            detail_df.loc[detail_df["label"] == 0, "score"],
        ],
        tick_labels=["rank1", "rank_gt1"],
        patch_artist=True,
        boxprops=dict(facecolor="#dbeafe"),
        medianprops=dict(color="#111827", linewidth=1.5),
    )
    ax_box.set_title("Reward Score by Binary Label")
    ax_box.set_ylabel("Reward score")

    ax_rank = fig.add_subplot(grid[3, 1])
    if not rank_group_df.empty:
        x = np.arange(len(rank_group_df))
        ax_rank.bar(x, rank_group_df["mean_score"], color="#4c78a8", alpha=0.85)
        ax_rank.set_xticks(x, labels=rank_group_df["rank_group"])
        for idx, count in enumerate(rank_group_df["count"]):
            ax_rank.text(idx, float(rank_group_df["mean_score"].iloc[idx]), f"n={count}", ha="center", va="bottom", fontsize=8)
    ax_rank.set_title("Mean Reward by Rank Group")
    ax_rank.set_xlabel("Rank group")
    ax_rank.set_ylabel("Mean reward score")

    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_outputs(output_dir, detail_df, summary, rank_group_df, summary_df):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    details_csv_path = output_root / "rank1_details.csv"
    rank_group_csv_path = output_root / "rank_groups.csv"
    summary_json_path = output_root / "summary.json"
    dashboard_png_path = output_root / "dashboard.png"
    summary_csv_path = output_root / "summary_table.csv"

    detail_df.to_csv(details_csv_path, index=False)
    rank_group_df.to_csv(rank_group_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    save_dashboard(detail_df, summary, rank_group_df, dashboard_png_path)

    return {
        "details_csv_path": str(details_csv_path),
        "rank_group_csv_path": str(rank_group_csv_path),
        "summary_json_path": str(summary_json_path),
        "summary_csv_path": str(summary_csv_path),
        "dashboard_png_path": str(dashboard_png_path),
    }


def maybe_init_wandb(args, resolved_model_path, reward_reduction):
    if not args.use_wandb:
        return None
    if wandb is None:
        raise ImportError("wandb is not installed but --use-wandb was requested.")
    run_name = args.wandb_run_name or f"{args.mode}_{resolved_model_path.parent.name}_rank1"
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        name=run_name,
        config={
            "mode": args.mode,
            "data_dir": args.data_dir,
            "model_path": str(resolved_model_path),
            "len_query": args.len_query,
            "batch_size": args.batch_size,
            "reward_source": "reward_model.get_reward",
            "reward_reduction": reward_reduction,
            "reward_apply_tanh": args.apply_tanh,
            "label_definition": "rank == 1 vs rank > 1",
            "max_files": args.max_files,
            "max_rows": args.max_rows,
        },
        reinit=True,
    )


def maybe_log_wandb(run, summary, summary_df, rank_group_df, artifact_paths):
    if run is None:
        return
    run.log({f"eval/{key}": float(value) for key, value in summary.items() if pd.notna(value)})
    run.log({"eval/summary_table": wandb.Table(dataframe=summary_df)})
    if not rank_group_df.empty:
        run.log({"eval/rank_group_table": wandb.Table(dataframe=rank_group_df)})
    run.log({"eval/dashboard_png": wandb.Image(artifact_paths["dashboard_png_path"])})

    artifact = wandb.Artifact(name=f"rank1_f1_dashboard_{run.id}", type="evaluation")
    for key in artifact_paths.values():
        artifact.add_file(key)
    run.log_artifact(artifact)


def print_summary(summary, artifact_paths):
    print(
        "[DONE] "
        f"count={summary['count']} "
        f"positive_count={summary['positive_count']} "
        f"negative_count={summary['negative_count']} "
        f"f1_score={summary['f1_score']:.4f} "
        f"best_threshold={summary['best_threshold']:.4f}"
    )
    print(f"dashboard_png={artifact_paths['dashboard_png_path']}")
    print(f"details_csv={artifact_paths['details_csv_path']}")
    print(f"rank_group_csv={artifact_paths['rank_group_csv_path']}")
    print(f"summary_json={artifact_paths['summary_json_path']}")


def main():
    args = parse_args()
    resolved_model_path = resolve_model_path(args.model_path)
    reward_model = load_reward_model(resolved_model_path)
    reward_reduction = resolve_reward_reduction(reward_model, args.reward_reduction)

    run = maybe_init_wandb(args, resolved_model_path, reward_reduction)
    detail_df = evaluate_rank1_dataset(
        reward_model=reward_model,
        data_dir=args.data_dir,
        len_query=args.len_query,
        batch_size=args.batch_size,
        reward_reduction=reward_reduction,
        apply_tanh=args.apply_tanh,
        max_files=args.max_files,
        max_rows=args.max_rows,
    )
    summary = build_summary(detail_df)
    rank_group_df = build_rank_group_frame(detail_df, top_k_ranks=args.top_k_ranks)
    summary_df = build_summary_table(summary, args, resolved_model_path, reward_reduction)
    artifact_paths = save_outputs(
        output_dir=args.output_dir,
        detail_df=detail_df,
        summary=summary,
        rank_group_df=rank_group_df,
        summary_df=summary_df,
    )
    maybe_log_wandb(run, summary, summary_df, rank_group_df, artifact_paths)
    if run is not None:
        run.finish()
    print_summary(summary, artifact_paths)


if __name__ == "__main__":
    main()
