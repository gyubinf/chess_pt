import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "JaxPref"))
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.metrics import f1_score


import torch
from torch.utils.data import DataLoader
import jax
import jax.numpy as jnp
import wandb

from JaxPref.new_preference15 import ChessDataset, to_jax_batch, tensor_to_numpy
from JaxPref.jax_utils import init_rng

TEST_ROOT  = "/home/hail/chess_pairs_test"
MODEL_ROOT = "/home/hail/Desktop/chess_pt/JaxPref/reward_model/chess/PrefTransformer"
LEN_QUERY  = 4
BATCH_SIZE = 256

LEVEL_CFG = {
    "beginner_s98": {
        "eval_dir_a": os.path.join(TEST_ROOT, "begin_vs_merged_3/dataA"),
        "eval_dir_b": os.path.join(TEST_ROOT, "begin_vs_merged_3/dataB"),
        "model_path": os.path.join(MODEL_ROOT, "beginner_0402/s98/best_model.pkl"),
    },
    "intermediate_s98": {
        "eval_dir_a": os.path.join(TEST_ROOT, "inter_vs_merged_3/dataA"),
        "eval_dir_b": os.path.join(TEST_ROOT, "inter_vs_merged_3/dataB"),
        "model_path": os.path.join(MODEL_ROOT, "intermediate_0402/s98/best_model.pkl"),
    },
    "expert_s98": {
        "eval_dir_a": os.path.join(TEST_ROOT, "exp_vs_merged_3/dataA"),
        "eval_dir_b": os.path.join(TEST_ROOT, "exp_vs_merged_3/dataB"),
        "model_path": os.path.join(MODEL_ROOT, "expert_0402/s98/best_model.pkl"),
    },
}


def compute_paired_rewards(reward_model, eval_dir_a, eval_dir_b, len_query, batch_size):
    dataset = ChessDataset(
        data_dir_1=eval_dir_a,
        data_dir_2=eval_dir_b,
        len_query=len_query,
        label_mode='prob',
        enforce_prob_order=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_r1, all_r2, all_logits, all_labels = [], [], [], []

    for i, b in enumerate(loader):
        b_np = tensor_to_numpy(b)
        batch = to_jax_batch(b_np)

        out = reward_model.predict_pair_rewards(batch)
        r1 = np.asarray(out["r1"]).reshape(-1)
        r2 = np.asarray(out["r2"]).reshape(-1)

        logits = reward_model._eval_pref_step(
            reward_model.train_states, jax.random.PRNGKey(0), batch
        )

        all_r1.append(r1)
        all_r2.append(r2)
        all_logits.append(np.asarray(logits))
        all_labels.append(b_np["labels"])

        gap = r1 - r2
        print(
            f"  batch {i+1:3d}/{len(loader)} | n={len(r1):4d} | "
            f"r1={r1.mean():.4f} r2={r2.mean():.4f} | gap={gap.mean():.4f}"
        )
        wandb.log({
            "batch/r1_mean": float(r1.mean()),
            "batch/r2_mean": float(r2.mean()),
            "batch/gap_mean": float(gap.mean()),
        }, step=i)

    return (
        np.concatenate(all_r1),
        np.concatenate(all_r2),
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def evaluate(reward_model, eval_dir_a, eval_dir_b, len_query, batch_size):
    print(f"\n[paired eval]")
    print(f"  dataA (mode)     : {eval_dir_a}")
    print(f"  dataB (non-mode) : {eval_dir_b}")

    all_r1, all_r2, all_logits, all_labels = compute_paired_rewards(
        reward_model, eval_dir_a, eval_dir_b, len_query, batch_size
    )

    prob = np.asarray(jax.nn.softmax(jnp.array(all_logits), axis=1)[:, 0])
    pred_labels = (prob >= 0.5).astype(int)

    valid = (all_labels[:, 0] != 0.5)
    pred_labels = pred_labels[valid]
    true_labels = all_labels[valid, 0].astype(int)

    pw_f1 = float(f1_score(true_labels, pred_labels, average="macro", zero_division=0))

    print(f"\n  total pairs (tie 제외) : {len(pred_labels)}")
    print(f"  macro F1     : {pw_f1:.4f}")
    print(f"  r1(mode) mean/std : {all_r1.mean():.4f} / {all_r1.std():.4f}")
    print(f"  r2(non)  mean/std : {all_r2.mean():.4f} / {all_r2.std():.4f}")
    print(f"  gap mean          : {(all_r1 - all_r2).mean():.4f}")

    return all_r1, all_r2, pw_f1




def plot_kde(r1, r2, level, save_path=None):
    x_min = min(r1.min(), r2.min())
    x_max = max(r1.max(), r2.max())
    margin = (x_max - x_min) * 0.1 if x_max > x_min else 1.0
    x = np.linspace(x_min - margin, x_max + margin, 400)

    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        y1 = gaussian_kde(r1)(x)
        y2 = gaussian_kde(r2)(x)
        ax.plot(x, y1, color="#1f77b4", linewidth=2, label="mode (dataA)")
        ax.fill_between(x, y1, alpha=0.3, color="#1f77b4")
        ax.plot(x, y2, color="#ff7f0e", linewidth=2, label="non-mode (dataB)")
        ax.fill_between(x, y2, alpha=0.3, color="#ff7f0e")
        ax.fill_between(x, np.minimum(y1, y2), alpha=0.4, color="gray", label="overlap")
    except np.linalg.LinAlgError:
        ax.text(0.5, 0.5, "KDE failed (singular)", transform=ax.transAxes, ha="center")

    ax.set_xlabel("reward")
    ax.set_ylabel("density")
    ax.set_title(f"{level} reward distribution")
    ax.legend()
    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"  KDE saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)



def run_level(level, save_dir="/tmp/f1_1_kde"):
    cfg = LEVEL_CFG[level]
    print(f"\n{'='*60}")
    print(f"  Level : {level}")
    print(f"  Model : {cfg['model_path']}")
    print(f"{'='*60}")

    wandb.init(
        project="pf_test",
        entity="hails",
        name=level,
        config={"level": level, "len_query": LEN_QUERY, "batch_size": BATCH_SIZE},
    )

    init_rng(42)
    with open(cfg["model_path"], "rb") as f:
        reward_model = pickle.load(f)["reward_model"]

    r1, r2, f1 = evaluate(
        reward_model,
        cfg["eval_dir_a"],
        cfg["eval_dir_b"],
        LEN_QUERY,
        BATCH_SIZE,
    )

    kde_path = os.path.join(save_dir, f"{level}_kde.png")
    plot_kde(r1, r2, level, save_path=kde_path)

    wandb.log({
        "macro_f1": f1,
        "r1_mean": float(r1.mean()),
        "r2_mean": float(r2.mean()),
        "gap_mean": float((r1 - r2).mean()),
        "r1_std": float(r1.std()),
        "r2_std": float(r2.std()),
        "kde": wandb.Image(plt.imread(kde_path)),
    })
    wandb.finish()

    return {"level": level, "macro_f1": f1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--level", default="all",
        choices=["beginner", "intermediate", "expert", "all"],
        help="평가할 레벨 (default: all)",
    )
    parser.add_argument(
        "--save_dir", default="/home/hail/Desktop/chess_pt/f1_kde",
        help="KDE 이미지 저장 디렉토리 (default: /tmp/f1_1_kde)",
    )
    args = parser.parse_args()

    levels = list(LEVEL_CFG.keys()) if args.level == "all" else [args.level]

    results = []
    for lv in levels:
        results.append(run_level(lv, save_dir=args.save_dir))

    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['level']:12s} | macro_f1={r['macro_f1']:.4f}")
