import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.errors import EmptyDataError

MODE = "begin"
MODE_TO_POLICY_PATH = {
    "begin": "/media/hail/HDD/HDD/game_policies/begin_policies",
    "inter": "/media/hail/HDD/HDD/game_policies/inter_policies",
    "exp": "/media/hail/HDD/HDD/game_policies/exp_policies",
}
TOPK = 5
OUTPUT_DIR = "policy_plot"
POINTS_MAX_PER_RANK = 800
USE_GGPLOT_STYLE = True

def iter_policy_csvs(policy_path):
    if os.path.isdir(policy_path):
        for name in sorted(os.listdir(policy_path)):
            if name.endswith(".csv"):
                yield os.path.join(policy_path, name)
    elif os.path.isfile(policy_path) and policy_path.endswith(".csv"):
        yield policy_path
    else:
        raise ValueError(f"Invalid policy path: {policy_path}")

def load_topk_probs(policy_path, topk=5, chunksize=300_000):
    rows = []
    for csv_path in iter_policy_csvs(policy_path):
        try:
            reader = pd.read_csv(csv_path, usecols=["rank", "prob"], chunksize=chunksize)
            for chunk in reader:
                chunk = chunk.dropna(subset=["rank", "prob"])
                chunk["rank"] = chunk["rank"].astype(int)
                chunk = chunk[(chunk["rank"] >= 1) & (chunk["rank"] <= topk)]
                if not chunk.empty:
                    rows.append(chunk[["rank", "prob"]])
        except (EmptyDataError, ValueError):
            continue
    if not rows:
        raise ValueError(f"No usable rows found in: {policy_path}")
    out = pd.concat(rows, ignore_index=True)
    out["rank"] = out["rank"].astype(str)
    return out

def load_topk_probs_multi(policy_paths, topk=5, chunksize=300_000):
    rows = []
    for path in policy_paths:
        df = load_topk_probs(policy_path=path, topk=topk, chunksize=chunksize)
        rows.append(df)
    if not rows:
        raise ValueError("No usable rows found in input paths")
    return pd.concat(rows, ignore_index=True)

def set_plot_style():
    if USE_GGPLOT_STYLE:
        plt.style.use("ggplot")
    else:
        sns.set_theme(style="ticks", context="paper", font_scale=1.2)

def plot_topk_combined(df, topk, output_png, max_points_per_rank=800):
    set_plot_style()
    
    order = [f"best{i}" for i in range(1, topk + 1)]
    plot_df = df.copy()
    plot_df["rank"] = plot_df["rank"].astype(int)
    plot_df["best_rank"] = plot_df["rank"].map(lambda x: f"best{x}")

    sampled = []
    for label in order:
        sub = plot_df[plot_df["best_rank"] == label]
        if len(sub) > max_points_per_rank:
            sub = sub.sample(max_points_per_rank, random_state=42)
        sampled.append(sub)
    sampled_df = pd.concat(sampled, ignore_index=True)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    sns.boxplot(
        data=plot_df,
        x="best_rank",
        y="prob",
        order=order,
        fliersize=0,
        width=0.5,
        color="white",
        linewidth=1.5,
        ax=ax
    )

    sns.stripplot(
        data=sampled_df,
        x="best_rank",
        y="prob",
        order=order,
        palette="Blues_r",
        hue="best_rank",
        legend=False,
        size=3,
        alpha=0.3,
        jitter=0.2,
        zorder=0,
        ax=ax
    )

    title = f"Top-{topk} Policy Distribution (Box + Strip)"
    ax.set_title(title, fontweight="normal", pad=15)
    ax.set_xlabel("Best Action Rank", fontweight="normal")
    ax.set_ylabel("Policy Probability", fontweight="normal")
    ax.set_ylim(0.0, 1.0)
    
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()

def plot_topk_box_only(df, topk, output_png):
    set_plot_style()
    
    order = [f"best{i}" for i in range(1, topk + 1)]
    plot_df = df.copy()
    plot_df["rank"] = plot_df["rank"].astype(int)
    plot_df["best_rank"] = plot_df["rank"].map(lambda x: f"best{x}")

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)


    ax.yaxis.grid(True, linestyle='-', alpha=0.4, color='#e0e0e0')
    ax.set_axisbelow(True) # 그리드 선이 박스플롯 뒤로 가도록 설정

    sns.boxplot(
        data=plot_df,
        x="best_rank",
        y="prob",
        order=order,
        color="#3274A1",  # 첨부해주신 이미지와 동일한 톤의 차분한 파란색
        fliersize=2,
        width=0.5,
        linewidth=1.2,
        ax=ax
    )

    title = f"Top-{topk} Best Action Probability Distribution (Box Plot)"
    ax.set_title(title, pad=15)
    ax.set_xlabel("Best Action Rank")
    ax.set_ylabel("policy")
    ax.set_ylim(0.0, 1.0)
    
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    plt.close()

if __name__ == "__main__":
    if MODE not in MODE_TO_POLICY_PATH:
        raise ValueError(f"Invalid MODE: {MODE}. Use one of: {', '.join(MODE_TO_POLICY_PATH.keys())}")
    
    policy_path = MODE_TO_POLICY_PATH[MODE]
    combined_output_png = os.path.join(OUTPUT_DIR, f"{MODE}_top5_combined.png")
    box_only_output_png = os.path.join(OUTPUT_DIR, f"{MODE}_top5_box_only.png")
    overall_combined_output_png = os.path.join(OUTPUT_DIR, "overall_top5_combined.png")
    overall_box_only_output_png = os.path.join(OUTPUT_DIR, "overall_top5_box_only.png")

    out_dir = os.path.dirname(combined_output_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Loading data from {policy_path}...")
    df = load_topk_probs(policy_path=policy_path, topk=TOPK)
    
    print(f"Generating combined Box + Strip plot...")
    plot_topk_combined(
        df=df,
        topk=TOPK,
        output_png=combined_output_png,
        max_points_per_rank=POINTS_MAX_PER_RANK,
    )
    print(f"Saved combined plot to {combined_output_png}")

    print(f"Generating Box-only plot...")
    plot_topk_box_only(
        df=df,
        topk=TOPK,
        output_png=box_only_output_png,
    )
    print(f"Saved box-only plot to {box_only_output_png}")

    print("Loading data from all modes (begin/inter/exp)...")
    all_paths = [MODE_TO_POLICY_PATH[m] for m in ["begin", "inter", "exp"]]
    all_df = load_topk_probs_multi(policy_paths=all_paths, topk=TOPK)

    print("Generating overall combined Box + Strip plot...")
    plot_topk_combined(
        df=all_df,
        topk=TOPK,
        output_png=overall_combined_output_png,
        max_points_per_rank=POINTS_MAX_PER_RANK,
    )
    print(f"Saved overall combined plot to {overall_combined_output_png}")

    print("Generating overall Box-only plot...")
    plot_topk_box_only(
        df=all_df,
        topk=TOPK,
        output_png=overall_box_only_output_png,
    )
    print(f"Saved overall box-only plot to {overall_box_only_output_png}")
