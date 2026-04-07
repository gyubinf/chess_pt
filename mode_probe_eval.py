#!/usr/bin/env python3
import argparse
import os
import pickle

import chess
import jax.numpy as jnp
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from JaxPref.chess_convert import *
from JaxPref.jax_utils import batch_to_jax

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from plotnine import (
        aes,
        element_text,
        facet_wrap,
        geom_bar,
        geom_density,
        geom_text,
        ggsave,
        ggplot,
        labs,
        position_dodge,
        theme,
        theme_bw,
    )
except ImportError:
    ggplot = None

try:
    import wandb
except ImportError:
    wandb = None


SPECIAL_ACTION_ID = 0
MODES = ("beginner", "intermediate", "expert")


def maybe_init_wandb(args, job_type):
    if not args.use_wandb:
        return None
    if wandb is None:
        raise ImportError("wandb is not installed but --use-wandb was requested.")

    config = {
        "mode": args.mode,
        "len_query": args.len_query,
        "batch_size": args.batch_size,
        "reduction": args.reduction,
        "bar_metric": args.bar_metric,
        "compare_all_modes": args.compare_all_modes,
        "job_type": job_type,
    }
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        name=args.wandb_run_name or None,
        job_type=job_type,
        config=config,
        reinit=True,
    )


def maybe_log_wandb(run, metrics, summary_df=None, extra=None):
    if run is None:
        return
    payload = dict(metrics)
    if extra:
        payload.update(extra)
    run.log(payload)

    if summary_df is not None and not summary_df.empty:
        run.log({"summary_table": wandb.Table(dataframe=summary_df)})


def maybe_finish_wandb(run):
    if run is not None:
        run.finish()


def uci_move_to_index(move):
    return 64 * move.from_square + move.to_square + 1


def encode_action(action, num_classes=4672):
    action = np.asarray(action, dtype=np.int32)
    one_hot_action = np.zeros((len(action), num_classes), dtype=np.float32)
    valid_mask = action > 0
    valid_idx = action[valid_mask] - 1
    one_hot_action[np.where(valid_mask)[0], valid_idx] = 1.0
    return one_hot_action


def tensor_to_numpy(batch):
    return {
        key: value.cpu().numpy() if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def to_jax_batch(batch):
    filtered = {}
    for key, value in batch.items():
        if isinstance(value, (str, bytes)):
            continue
        if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S", "O"):
            continue
        if isinstance(value, (list, tuple)) and len(value) > 0 and isinstance(value[0], str):
            continue
        filtered[key] = value
    return batch_to_jax(filtered)


def _parse_move_tokens(text):
    if text is None:
        return []
    text = str(text).strip().replace(",", " ")
    return [tok for tok in text.split() if tok]


def _extract_moves_from_df(df):
    if "move" in df.columns:
        raw_moves = [str(m).strip() for m in df["move"].dropna().tolist()]
    elif "trajectory" in df.columns and len(df["trajectory"].dropna()) > 0:
        raw_moves = _parse_move_tokens(df["trajectory"].dropna().iloc[-1])
    elif {"prefix", "last_move"}.issubset(df.columns):
        last_row = df.iloc[-1]
        raw_moves = _parse_move_tokens(last_row.get("prefix", "")) + _parse_move_tokens(
            last_row.get("last_move", "")
        )
    elif "last_move" in df.columns and len(df["last_move"].dropna()) > 0:
        raw_moves = _parse_move_tokens(df["last_move"].dropna().iloc[-1])
    else:
        raise KeyError(
            "No usable move column found. Expected one of: "
            "'move', 'trajectory', or ('prefix' + 'last_move'). "
            f"Available columns: {list(df.columns)}"
        )

    if len(raw_moves) == 0:
        raise ValueError("No move tokens found in dataframe.")

    return [chess.Move.from_uci(m) for m in raw_moves]


def collect_single(df, len_query):
    moves = _extract_moves_from_df(df)
    states = []
    board = chess.Board()
    observations_grp, actions_grp, timesteps_grp = [], [], []

    for timestep, move in enumerate(moves):
        states.append(get_board_features(board))
        observations_grp.append(
            get_lc0_input_planes(
                stack_observations(states[: timestep + 1], history_size=8)
            )
        )
        board.push(move)
        actions_grp.append(uci_move_to_index(move))
        timesteps_grp.append(timestep)

    if len(observations_grp) >= 2:
        observations = np.array(observations_grp[:-1], dtype=np.float32)
        actions = np.array(actions_grp[:-1], dtype=np.int32)
        timesteps = np.array(timesteps_grp[:-1], dtype=np.int32)
    elif len(observations_grp) == 1:
        observations = np.array(observations_grp, dtype=np.float32)
        actions = np.array(actions_grp, dtype=np.int32)
        timesteps = np.array(timesteps_grp, dtype=np.int32)
    else:
        raise ValueError("No move found in dataframe.")

    attn_mask = np.ones((len(observations),), dtype=np.int32)
    if len(observations) > len_query:
        observations = observations[-len_query:]
        actions = actions[-len_query:]
        timesteps = timesteps[-len_query:]
        attn_mask = attn_mask[-len_query:]
    elif len(observations) < len_query:
        pad_width = len_query - len(observations)
        obs_shape = observations.shape[1:]
        observations = np.concatenate(
            [np.zeros((pad_width, *obs_shape), dtype=np.float32), observations], axis=0
        )
        actions = np.concatenate(
            [np.full((pad_width,), SPECIAL_ACTION_ID, dtype=np.int32), actions], axis=0
        )
        timesteps = np.concatenate(
            [np.full((pad_width,), -1, dtype=np.int32), timesteps], axis=0
        )
        attn_mask = np.concatenate(
            [np.zeros((pad_width,), dtype=np.int32), attn_mask], axis=0
        )

    return {
        "observations": np.transpose(observations, (0, 2, 3, 1)),
        "actions": encode_action(actions, 4672).reshape(len_query, 4672),
        "timestep": timesteps,
        "attn_mask": attn_mask,
    }


class SingleChessDataset(Dataset):
    def __init__(self, data_dir, mode, len_query=5):
        self.data_dir = data_dir
        self.mode = mode
        self.len_query = len_query
        self.file_list = sorted(
            [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".csv")]
        )
        if len(self.file_list) == 0:
            raise ValueError(f"No csv files found in {data_dir}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        df = pd.read_csv(path)
        batch = collect_single(df, self.len_query)
        batch["mode"] = self.mode
        batch["file_path"] = path
        if "rank" in df.columns:
            batch["rank"] = np.array(float(df["rank"].dropna().iloc[-1]), dtype=np.float32)
        if "prob" in df.columns:
            batch["prob"] = np.array(float(df["prob"].dropna().iloc[-1]), dtype=np.float32)
        return batch


def load_reward_model(model_path):
    with open(model_path, "rb") as handle:
        data = pickle.load(handle)
    return data["reward_model"]


def reduce_sequence_rewards(seq_rewards, attn_mask, reduction):
    seq_rewards = np.asarray(seq_rewards)
    if seq_rewards.ndim == 1:
        seq_rewards = seq_rewards[:, None]
    if seq_rewards.ndim == 3 and seq_rewards.shape[-1] == 1:
        seq_rewards = seq_rewards[..., 0]
    if seq_rewards.ndim != 2:
        seq_rewards = seq_rewards.reshape(seq_rewards.shape[0], -1)

    attn_mask = np.asarray(attn_mask).astype(bool)
    out = []
    for rewards, mask in zip(seq_rewards, attn_mask):
        valid = rewards[mask]
        if len(valid) == 0:
            out.append(np.nan)
        elif reduction == "mean":
            out.append(float(np.mean(valid)))
        elif reduction == "sum":
            out.append(float(np.sum(valid)))
        elif reduction == "last":
            out.append(float(valid[-1]))
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")
    return np.asarray(out, dtype=np.float32)


def get_single_rewards(reward_model, batch_np, reduction):
    batch_jax = to_jax_batch(batch_np)

    if hasattr(reward_model, "get_reward"):
        out = reward_model.get_reward(batch_jax)
        seq_rewards = out[0] if isinstance(out, tuple) else out
        return reduce_sequence_rewards(seq_rewards, batch_np["attn_mask"], reduction)

    raise RuntimeError("reward_model does not expose get_reward(batch)")


def evaluate_mode_dataset(reward_model, dataset, batch_size=256, reduction="mean"):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    scores, ranks, probs, file_paths = [], [], [], []

    for batch in loader:
        batch_np = tensor_to_numpy(batch)
        batch_scores = get_single_rewards(reward_model, batch_np, reduction)
        scores.append(batch_scores)
        if "rank" in batch_np:
            ranks.append(np.asarray(batch_np["rank"]).reshape(-1))
        if "prob" in batch_np:
            probs.append(np.asarray(batch_np["prob"]).reshape(-1))
        if "file_path" in batch_np:
            batch_paths = batch_np["file_path"]
            if isinstance(batch_paths, (list, tuple)):
                file_paths.extend([str(path) for path in batch_paths])
            else:
                file_paths.extend([str(path) for path in np.asarray(batch_paths).reshape(-1).tolist()])

    scores = np.concatenate(scores, axis=0) if scores else np.array([], dtype=np.float32)
    result = {
        "count": int(len(scores)),
        "mean_score": float(np.nanmean(scores)) if len(scores) > 0 else np.nan,
        "std_score": float(np.nanstd(scores)) if len(scores) > 0 else np.nan,
        "scores": scores,
    }
    if ranks:
        rank_values = np.concatenate(ranks, axis=0)
        result["mean_rank"] = float(np.nanmean(rank_values))
        result["ranks"] = rank_values
    if probs:
        prob_values = np.concatenate(probs, axis=0)
        result["mean_prob"] = float(np.nanmean(prob_values))
        result["probs"] = prob_values
    if file_paths and len(file_paths) == len(scores):
        result["file_paths"] = file_paths
    return result


def build_density_frame(results):
    rows = []
    for model_mode, mode_result in results.items():
        for dataset_mode, metrics in mode_result.items():
            for score in metrics["scores"]:
                rows.append(
                    {
                        "model_mode": model_mode,
                        "dataset_mode": dataset_mode,
                        "score": float(score),
                    }
                )
    return pd.DataFrame(rows)


def build_summary_frame(results):
    rows = []
    for model_mode, mode_result in results.items():
        for dataset_mode, metrics in mode_result.items():
            rows.append(
                {
                    "model_mode": model_mode,
                    "dataset_mode": dataset_mode,
                    "mean_score": metrics["mean_score"],
                    "std_score": metrics["std_score"],
                    "count": metrics["count"],
                    "mean_rank": metrics.get("mean_rank", np.nan),
                    "mean_prob": metrics.get("mean_prob", np.nan),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["dataset_mode"] = pd.Categorical(df["dataset_mode"], categories=list(MODES), ordered=True)
        df["model_mode"] = pd.Categorical(df["model_mode"], categories=list(MODES), ordered=True)
        df = df.sort_values(["model_mode", "dataset_mode"]).reset_index(drop=True)
    return df


def ensure_parent_dir(path):
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def build_single_dataset_frame(metrics, mode):
    scores = np.asarray(metrics.get("scores", []), dtype=np.float32).reshape(-1)
    df = pd.DataFrame({"score": scores})
    if df.empty:
        return df

    df["dataset_mode"] = mode

    file_paths = metrics.get("file_paths")
    if file_paths is not None and len(file_paths) == len(df):
        df["file_path"] = file_paths
        df["file_name"] = [os.path.basename(path) for path in file_paths]

    ranks = metrics.get("ranks")
    if ranks is not None and len(ranks) == len(df):
        df["rank"] = ranks

    probs = metrics.get("probs")
    if probs is not None and len(probs) == len(df):
        df["prob"] = probs

    df = df.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
    df["score_rank_desc"] = np.arange(1, len(df) + 1)
    return df


def build_extremes_frame(score_df, top_k):
    if score_df.empty:
        return score_df.copy()

    k = max(1, min(int(top_k), len(score_df)))
    top_df = score_df.head(k).copy()
    top_df["bucket"] = "top"

    bottom_df = score_df.tail(k).copy()
    bottom_df = bottom_df.sort_values("score", ascending=True, na_position="last").reset_index(drop=True)
    bottom_df["bucket"] = "bottom"

    return pd.concat([top_df, bottom_df], ignore_index=True)


def plot_single_dataset_histogram(score_df, output_path, mode, reduction):
    if plt is None:
        raise ImportError("matplotlib is required for single-dataset histogram output.")
    if score_df.empty:
        raise ValueError("No reward values available to plot.")

    valid_scores = score_df["score"].dropna().astype(float)
    if len(valid_scores) == 0:
        raise ValueError("All reward values are NaN; cannot draw histogram.")

    ensure_parent_dir(output_path)
    bins = min(40, max(10, int(np.sqrt(len(valid_scores)))))
    mean_score = float(valid_scores.mean())
    median_score = float(valid_scores.median())

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(valid_scores, bins=bins, color="#4c72b0", alpha=0.75, edgecolor="white")
    ax.axvline(mean_score, color="#dd8452", linestyle="--", linewidth=2, label=f"mean={mean_score:.3f}")
    ax.axvline(
        median_score,
        color="#55a868",
        linestyle="-.",
        linewidth=2,
        label=f"median={median_score:.3f}",
    )
    ax.set_title(f"{mode} reward distribution ({reduction})")
    ax.set_xlabel("reward")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def print_extreme_examples(score_df, top_k):
    if score_df.empty:
        print("[INFO] no reward rows available.")
        return

    k = max(1, min(int(top_k), len(score_df)))
    top_df = score_df.head(k)
    bottom_df = score_df.tail(k).sort_values("score", ascending=True, na_position="last")

    print(f"[TOP {k}] highest reward samples")
    for _, row in top_df.iterrows():
        parts = [f"score={row['score']:.4f}"]
        if "rank" in row and pd.notna(row["rank"]):
            parts.append(f"rank={int(row['rank'])}")
        if "prob" in row and pd.notna(row["prob"]):
            parts.append(f"prob={row['prob']:.4f}")
        if "file_name" in row and pd.notna(row["file_name"]):
            parts.append(f"file={row['file_name']}")
        print("  " + ", ".join(parts))

    print(f"[BOTTOM {k}] lowest reward samples")
    for _, row in bottom_df.iterrows():
        parts = [f"score={row['score']:.4f}"]
        if "rank" in row and pd.notna(row["rank"]):
            parts.append(f"rank={int(row['rank'])}")
        if "prob" in row and pd.notna(row["prob"]):
            parts.append(f"prob={row['prob']:.4f}")
        if "file_name" in row and pd.notna(row["file_name"]):
            parts.append(f"file={row['file_name']}")
        print("  " + ", ".join(parts))


def save_single_dataset_outputs(args, metrics):
    score_df = build_single_dataset_frame(metrics, args.mode)
    if score_df.empty:
        print("[WARN] no score rows to save for single-dataset run.")
        return None

    if args.single_scores_csv_path:
        ensure_parent_dir(args.single_scores_csv_path)
        score_df.to_csv(args.single_scores_csv_path, index=False)
        print(f"saved per-file reward csv -> {args.single_scores_csv_path}")

    if args.single_extremes_csv_path:
        extremes_df = build_extremes_frame(score_df, args.single_top_k)
        ensure_parent_dir(args.single_extremes_csv_path)
        extremes_df.to_csv(args.single_extremes_csv_path, index=False)
        print(f"saved extremes csv -> {args.single_extremes_csv_path}")

    if args.single_hist_plot_path:
        plot_single_dataset_histogram(
            score_df=score_df,
            output_path=args.single_hist_plot_path,
            mode=args.mode,
            reduction=args.reduction,
        )
        print(f"saved histogram plot -> {args.single_hist_plot_path}")

    print_extreme_examples(score_df, args.single_top_k)
    return score_df


def plot_mode_density(results, output_path):
    if ggplot is None:
        raise ImportError("plotnine is required for ggplot-style visualization.")

    plot_df = build_density_frame(results)
    if plot_df.empty:
        raise ValueError("No reward values available to plot.")

    plot_df["dataset_mode"] = pd.Categorical(plot_df["dataset_mode"], categories=list(MODES), ordered=True)
    plot_df["model_mode"] = pd.Categorical(plot_df["model_mode"], categories=list(MODES), ordered=True)

    p = (
        ggplot(plot_df, aes(x="score", fill="dataset_mode", color="dataset_mode"))
        + geom_density(alpha=0.45, size=0.9)
        + facet_wrap("model_mode", ncol=1)
        + labs(
            title="Single-Sample Reward Density by Mode",
            x="Reward score",
            y="Density",
            fill="Dataset mode",
            color="Dataset mode",
        )
        + theme_bw()
        + theme(
            figure_size=(10, 10),
            plot_title=element_text(size=13),
            axis_title=element_text(size=11),
            axis_text=element_text(size=10),
        )
    )
    ggsave(plot=p, filename=output_path, dpi=300, verbose=False)


def plot_mode_bar(summary_df, output_path, metric="mean_score"):
    if ggplot is None:
        raise ImportError("plotnine is required for ggplot-style visualization.")
    if summary_df.empty:
        raise ValueError("No summary values available to plot.")

    label_df = summary_df.copy()
    label_df["label_text"] = label_df[metric].map(lambda x: f"{x:.3f}" if pd.notna(x) else "nan")

    p = (
        ggplot(summary_df, aes(x="dataset_mode", y=metric, fill="model_mode"))
        + geom_bar(stat="identity", position=position_dodge(width=0.8), width=0.7)
        + geom_text(
            aes(label="label_text", group="model_mode"),
            data=label_df,
            position=position_dodge(width=0.8),
            va="bottom",
            format_string="{}",
            size=8,
        )
        + labs(
            title=f"{metric} by Model Mode and Dataset Mode",
            x="Dataset mode",
            y=metric,
            fill="Model mode",
        )
        + theme_bw()
        + theme(
            figure_size=(10, 6),
            plot_title=element_text(size=13),
            axis_title=element_text(size=11),
            axis_text=element_text(size=10),
        )
    )
    ggsave(plot=p, filename=output_path, dpi=300, verbose=False)


def build_default_mode_configs():
    return {
        "expert": {
            "model_path": "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/expert/s5/model.pkl",
            "data_dir": "/media/hail/HDD/HDD/chess_mode_f1/expert",
        },
        "intermediate": {
            "model_path": "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/intermediate/s5/model.pkl",
            "data_dir": "/media/hail/HDD/HDD/chess_mode_f1/intermediate",
        },
        "beginner": {
            "model_path": "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer/beginner/s5/model.pkl",
            "data_dir": "/media/hail/HDD/HDD/chess_mode_f1/beginner",
        },
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(MODES), default="expert")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--len-query", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--reduction", choices=["mean", "sum", "last"], default="mean")
    parser.add_argument("--plot-path", type=str, default="output_data/mode_probe_density.png")
    parser.add_argument("--bar-plot-path", type=str, default="output_data/mode_probe_bar.png")
    parser.add_argument("--bar-metric", choices=["mean_score", "std_score", "mean_rank", "mean_prob"], default="mean_score")
    parser.add_argument("--summary-csv-path", type=str, default="output_data/mode_probe_summary.csv")
    parser.add_argument("--compare-all-modes", action="store_true")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="chess-pref-eval")
    parser.add_argument("--wandb-entity", type=str, default="")
    parser.add_argument("--wandb-run-name", type=str, default="")
    parser.add_argument(
        "--single-scores-csv-path",
        type=str,
        default="output_data/single_reward_scores.csv",
        help="Per-file reward scores for single-dataset runs.",
    )
    parser.add_argument(
        "--single-hist-plot-path",
        type=str,
        default="output_data/single_reward_hist.png",
        help="Histogram plot path for single-dataset runs.",
    )
    parser.add_argument(
        "--single-extremes-csv-path",
        type=str,
        default="output_data/single_reward_extremes.csv",
        help="Top / bottom reward rows for single-dataset runs.",
    )
    parser.add_argument(
        "--single-top-k",
        type=int,
        default=10,
        help="How many highest / lowest reward rows to print and save.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run = maybe_init_wandb(args, job_type="mode_probe")

    try:
        if args.compare_all_modes:
            configs = build_default_mode_configs()
            results = {}

            for model_mode, model_cfg in configs.items():
                reward_model = load_reward_model(model_cfg["model_path"])
                results[model_mode] = {}

                for dataset_mode, dataset_cfg in configs.items():
                    dataset = SingleChessDataset(
                        dataset_cfg["data_dir"],
                        mode=dataset_mode,
                        len_query=args.len_query,
                    )
                    results[model_mode][dataset_mode] = evaluate_mode_dataset(
                        reward_model,
                        dataset,
                        batch_size=args.batch_size,
                        reduction=args.reduction,
                    )

            os.makedirs(os.path.dirname(args.plot_path) or ".", exist_ok=True)
            os.makedirs(os.path.dirname(args.bar_plot_path) or ".", exist_ok=True)
            os.makedirs(os.path.dirname(args.summary_csv_path) or ".", exist_ok=True)

            plot_mode_density(results, args.plot_path)
            summary_df = build_summary_frame(results)
            summary_df.to_csv(args.summary_csv_path, index=False)
            plot_mode_bar(summary_df, args.bar_plot_path, metric=args.bar_metric)

            for model_mode, mode_result in results.items():
                print(f"[{model_mode}]")
                for dataset_mode, metrics in mode_result.items():
                    print(
                        f"  {dataset_mode}: "
                        f"mean_score={metrics['mean_score']:.4f}, "
                        f"std_score={metrics['std_score']:.4f}, "
                        f"count={metrics['count']}"
                    )
                    maybe_log_wandb(
                        run,
                        {
                            "model_mode": model_mode,
                            "dataset_mode": dataset_mode,
                            "mean_score": metrics["mean_score"],
                            "std_score": metrics["std_score"],
                            "count": metrics["count"],
                            "mean_rank": metrics.get("mean_rank", np.nan),
                            "mean_prob": metrics.get("mean_prob", np.nan),
                        },
                    )

            maybe_log_wandb(
                run,
                {},
                summary_df=summary_df,
                extra={
                    "density_plot_path": args.plot_path,
                    "bar_plot_path": args.bar_plot_path,
                    "summary_csv_path": args.summary_csv_path,
                },
            )
            print(f"saved density plot -> {args.plot_path}")
            print(f"saved bar plot -> {args.bar_plot_path}")
            print(f"saved summary csv -> {args.summary_csv_path}")
            return

        if not args.data_dir or not args.model_path:
            raise ValueError("Single-mode probing requires --data-dir and --model-path.")

        dataset = SingleChessDataset(args.data_dir, mode=args.mode, len_query=args.len_query)
        reward_model = load_reward_model(args.model_path)
        metrics = evaluate_mode_dataset(
            reward_model,
            dataset,
            batch_size=args.batch_size,
            reduction=args.reduction,
        )
        score_df = save_single_dataset_outputs(args, metrics)
        print(
            f"mode={args.mode}, "
            f"mean_score={metrics['mean_score']:.4f}, "
            f"std_score={metrics['std_score']:.4f}, "
            f"count={metrics['count']}"
        )
        maybe_log_wandb(
            run,
            {
                "mode": args.mode,
                "mean_score": metrics["mean_score"],
                "std_score": metrics["std_score"],
                "count": metrics["count"],
                "mean_rank": metrics.get("mean_rank", np.nan),
                "mean_prob": metrics.get("mean_prob", np.nan),
            },
            summary_df=score_df.head(200) if score_df is not None else None,
            extra={
                "single_scores_csv_path": args.single_scores_csv_path,
                "single_hist_plot_path": args.single_hist_plot_path,
                "single_extremes_csv_path": args.single_extremes_csv_path,
            },
        )
    finally:
        maybe_finish_wandb(run)


if __name__ == "__main__":
    main()
