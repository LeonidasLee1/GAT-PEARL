"""47 个 test task 上的总体训练曲线。

样式 / 配色对齐本目录旧版 overall 图，数据用当前仓库 results/。

方法与数据：
  Meta few-shot     results/fewshot/meta/task<id>/seed{0,1,2}/eval.csv
  HSAC              results/hsac/task<id>/seed{0,1,2}/hsac/eval.csv
  Single-task HSAC  results/hsac/task<id>/seed{0,1,2}/single-task hsac/eval.csv
  Multi-task HSAC   results/hsac/task<id>/seed{0,1,2}/multi-task hsac/eval.csv
  CSAC              results/csac/task<id>/seed{0,1,2}/eval.csv
  LIO               results/lio/task<id>/seed{0,1,2}/eval.csv
  Greedy            results/greedy/task<id>/seed0/*/summary.json
                    只取 match_q=30 / charge_q=15 / reloc=0

纵轴：运营收益 / 1000（Reward ×10³）。阴影带是 47 个 task 的 ±1σ

用法（仓库根目录）：
  python Draw_paper_figs/Results_and_analysis/Draw_overall_smooth.py
"""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG_SUBDIR = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "paper_figs", FIG_SUBDIR)
SEEDS = (0, 1, 2)
GREEDY_MATCH_Q = 30
GREEDY_CHARGE_Q = 15.0
GREEDY_RELOC = 0.0
SMOOTH_WINDOW = 10

STYLES = {
    "GAT-PEARL (Ours)": dict(
        line="#C87F00", fill="#E8973A", fill_alpha=0.25,
        ls="-", lw=2.0, zorder=6,
    ),
    "Single task hierarchical SAC Few-Shot Learning": dict(
        line="#6A2380", fill="#9B4FBF", fill_alpha=0.15,
        ls="-.", lw=2.0, zorder=5,
    ),
    "Multi task hierarchical SAC Few-Shot Learning": dict(
        line="#8B4C1B", fill="#D4A574", fill_alpha=0.22,
        ls=(0, (4, 1.5, 1, 1.5)), lw=2.0, zorder=5,
    ),
    "LIO-BC": dict(
        line="#FF1493", fill="#FF69B4", fill_alpha=0.20,
        ls=(0, (14, 3, 2, 3, 2, 3)), lw=2.0, zorder=4,
    ),
    "Hierarchical SAC": dict(
        line="#2C82BE", fill="#4A9BD4", fill_alpha=0.25,
        ls=(0, (1, 1)), lw=2.0, zorder=3,
    ),
    "Centralized SAC": dict(
        line="#226C31", fill="#4CAF6E", fill_alpha=0.20,
        ls="--", lw=2.0, zorder=2,
    ),
    "Rule-based Greedy": dict(
        line="#999999", fill="#D9D9D9", fill_alpha=0.25,
        ls=(9, (1, 5)), lw=2.0, zorder=1,
    ),
}


def task_ids():
    ids = []
    for d in glob.glob(os.path.join(ROOT, "results", "fewshot", "meta", "task*")):
        ids.append(int(re.search(r"task(\d+)$", os.path.basename(d)).group(1)))
    if len(ids) != 47:
        raise ValueError(f"fewshot/meta 应有 47 个 task，实际 {len(ids)}")
    return sorted(ids)


def load_series(path, xcol, ycol):
    df = pd.read_csv(path)
    if len(df) == 0:
        raise ValueError(f"{path} 为空")
    s = df.set_index(xcol)[ycol].astype(float).sort_index()
    s.index = s.index.astype(int)
    if s.index.has_duplicates:
        raise ValueError(f"{path} 的 {xcol} 有重复")
    return s


def series_on_grid(s, grid):
    missing = [int(x) for x in grid if x not in s.index]
    if missing:
        raise KeyError(f"缺 epoch {missing[0]}.. 共 {len(missing)} 个")
    return s.loc[grid].to_numpy(dtype=float)


def common_grid(series_list, max_epoch):
    idx = None
    for s in series_list:
        cur = set(int(x) for x in s.index if x <= max_epoch)
        idx = cur if idx is None else idx.intersection(cur)
    grid = np.array(sorted(idx), dtype=int)
    if len(grid) < 2:
        raise ValueError(f"公共 epoch 不足两点: {grid.tolist()}")
    return grid


def smooth(arr, window=SMOOTH_WINDOW):
    if len(arr) < window:
        raise ValueError(f"曲线长度 {len(arr)} 小于平滑窗口 {window}")
    kernel = np.ones(window) / window
    pad = window // 2
    arr_pad = np.pad(arr, pad_width=pad, mode="edge")
    out = np.convolve(arr_pad, kernel, mode="valid")
    return out[: len(arr)]


def load_task_seed_mean(path_fn, tasks, xcol, ycol, grid):
    rows = []
    for tid in tasks:
        curves = []
        for seed in SEEDS:
            path = path_fn(tid, seed)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            curves.append(series_on_grid(load_series(path, xcol, ycol), grid))
        rows.append(np.mean(np.stack(curves, axis=0), axis=0))
    return np.stack(rows, axis=0)


def greedy_value(tid):
    hits = []
    pattern = os.path.join(ROOT, "results", "greedy", f"task{tid}", "seed0", "*", "summary.json")
    for sj in sorted(glob.glob(pattern)):
        meta = json.load(open(sj))
        if meta["match_q"] != GREEDY_MATCH_Q:
            continue
        if float(meta["reloc"]) != GREEDY_RELOC:
            continue
        if "charge_q" not in meta:
            continue
        if meta["charge_q"] is None:
            continue
        if abs(float(meta["charge_q"]) - GREEDY_CHARGE_Q) > 1e-9:
            continue
        hits.append(float(meta["windows"][0]["R"]))
    if len(hits) != 1:
        raise ValueError(f"task{tid} greedy 应恰好 1 条 match=30/charge=15/reloc=0，实际 {len(hits)}")
    return hits[0]


def plot_band(ax, x, mean, std, style):
    m = smooth(mean)
    s = smooth(std)
    ax.fill_between(
        x, m - s, m + s,
        color=style["fill"], alpha=style["fill_alpha"], linewidth=0, zorder=style["zorder"],
    )
    ax.plot(
        x, m,
        color=style["line"], linewidth=style["lw"], linestyle=style["ls"],
        zorder=style["zorder"], dash_capstyle="butt",
    )
    return m[-1]


def main():
    os.chdir(ROOT)
    tasks = task_ids()

    fewshot_paths = [
        os.path.join(ROOT, "results", "fewshot", "meta", f"task{tid}", f"seed{seed}", "eval.csv")
        for tid in tasks for seed in SEEDS
    ]
    hsac_paths = [
        os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "hsac", "eval.csv")
        for tid in tasks for seed in SEEDS
    ]
    warm_paths = [
        os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "single-task hsac", "eval.csv")
        for tid in tasks for seed in SEEDS
    ]
    mt369_paths = [
        os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "multi-task hsac", "eval.csv")
        for tid in tasks for seed in SEEDS
    ]
    csac_paths = [
        os.path.join(ROOT, "results", "csac", f"task{tid}", f"seed{seed}", "eval.csv")
        for tid in tasks for seed in SEEDS
    ]
    def lio_fn(tid, seed):
        return os.path.join(ROOT, "results", "lio", f"task{tid}", f"seed{seed}", "eval.csv")

    lio_paths = [lio_fn(tid, seed) for tid in tasks for seed in SEEDS]
    for p in fewshot_paths + hsac_paths + warm_paths + mt369_paths + csac_paths + lio_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(p)

    def fewshot_fn(tid, seed):
        return os.path.join(ROOT, "results", "fewshot", "meta", f"task{tid}", f"seed{seed}", "eval.csv")

    def hsac_fn(tid, seed):
        return os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "hsac", "eval.csv")

    def warm_fn(tid, seed):
        return os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "single-task hsac", "eval.csv")

    def mt369_fn(tid, seed):
        return os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "multi-task hsac", "eval.csv")

    def csac_fn(tid, seed):
        return os.path.join(ROOT, "results", "csac", f"task{tid}", f"seed{seed}", "eval.csv")

    fewshot_series = [load_series(p, "epoch", "return") for p in fewshot_paths]
    warm_series = [load_series(p, "epoch", "return") for p in warm_paths]
    mt369_series = [load_series(p, "epoch", "return") for p in mt369_paths]
    hsac_series = [load_series(p, "epoch", "return") for p in hsac_paths]
    csac_series = [load_series(p, "epoch", "return") for p in csac_paths]
    lio_series = [load_series(p, "episode", "R_global") for p in lio_paths]

    grid_1000_ours = common_grid(fewshot_series, max_epoch=1000)
    grid_1000_warm = common_grid(warm_series, max_epoch=1000)
    grid_1000_mt369 = common_grid(mt369_series, max_epoch=1000)
    grid_2000_hsac = common_grid(hsac_series, max_epoch=2000)
    grid_2000_csac = common_grid(csac_series, max_epoch=2000)
    grid_2000_lio = common_grid(lio_series, max_epoch=2000)
    print(f"tasks={len(tasks)}")
    print(f"  Ours            epoch {grid_1000_ours[0]}..{grid_1000_ours[-1]}  n={len(grid_1000_ours)}")
    print(f"  HSAC few-shot   epoch {grid_1000_warm[0]}..{grid_1000_warm[-1]}  n={len(grid_1000_warm)}")
    print(f"  HSAC mt369      epoch {grid_1000_mt369[0]}..{grid_1000_mt369[-1]}  n={len(grid_1000_mt369)}")
    print(f"  HSAC            epoch {grid_2000_hsac[0]}..{grid_2000_hsac[-1]}  n={len(grid_2000_hsac)}")
    print(f"  CSAC            epoch {grid_2000_csac[0]}..{grid_2000_csac[-1]}  n={len(grid_2000_csac)}")
    print(f"  LIO             epoch {grid_2000_lio[0]}..{grid_2000_lio[-1]}  n={len(grid_2000_lio)}")

    mats = {
        "GAT-PEARL (Ours)": load_task_seed_mean(fewshot_fn, tasks, "epoch", "return", grid_1000_ours),
        "Single task hierarchical SAC Few-Shot Learning": load_task_seed_mean(warm_fn, tasks, "epoch", "return", grid_1000_warm),
        "Multi task hierarchical SAC Few-Shot Learning": load_task_seed_mean(mt369_fn, tasks, "epoch", "return", grid_1000_mt369),
        "Hierarchical SAC": load_task_seed_mean(hsac_fn, tasks, "epoch", "return", grid_2000_hsac),
        "Centralized SAC": load_task_seed_mean(csac_fn, tasks, "epoch", "return", grid_2000_csac),
        "LIO-BC": load_task_seed_mean(lio_fn, tasks, "episode", "R_global", grid_2000_lio),
    }
    xs = {
        "GAT-PEARL (Ours)": grid_1000_ours,
        "Single task hierarchical SAC Few-Shot Learning": grid_1000_warm,
        "Multi task hierarchical SAC Few-Shot Learning": grid_1000_mt369,
        "Hierarchical SAC": grid_2000_hsac,
        "Centralized SAC": grid_2000_csac,
        "LIO-BC": grid_2000_lio,
    }
    x_full = grid_2000_hsac

    greedy_per_task = np.array([greedy_value(tid) for tid in tasks], dtype=float)

    mats = {k: v / 1000.0 for k, v in mats.items()}
    greedy_per_task = greedy_per_task / 1000.0

    rcParams["font.family"] = ["TeX Gyre Termes", "DejaVu Serif"]
    rcParams["mathtext.fontset"] = "stix"
    rcParams["axes.unicode_minus"] = False
    rcParams["axes.labelsize"] = 12
    rcParams["xtick.labelsize"] = 11
    rcParams["ytick.labelsize"] = 11
    plt.style.use("seaborn-v0_8-white")

    fig, (axins, ax) = plt.subplots(
        1, 2, figsize=(10.5, 5), layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 2.15]},
    )
    order = [
        "GAT-PEARL (Ours)",
        "Single task hierarchical SAC Few-Shot Learning",
        "Multi task hierarchical SAC Few-Shot Learning",
        "LIO-BC",
        "Hierarchical SAC",
        "Centralized SAC",
    ]
    last_vals = {}
    for name in order:
        wide = mats[name]
        x = xs[name]
        mean = wide.mean(axis=0)
        std = wide.std(axis=0, ddof=1)
        last_vals[name] = plot_band(ax, x, mean, std, STYLES[name])
        print(
            f"  {name:<36} ep0 {mean[0]:8.2f}  last {mean[-1]:8.2f} @ {int(x[-1])}  "
            f"std {std[-1]:6.2f}  n_task={wide.shape[0]}"
        )
        ax.plot([], [], color=STYLES[name]["line"], linewidth=STYLES[name]["lw"],
                linestyle=STYLES[name]["ls"], label=name)

    g_mean = float(greedy_per_task.mean())
    g_std = float(greedy_per_task.std(ddof=1))
    st = STYLES["Rule-based Greedy"]
    ax.fill_between(
        x_full, g_mean - g_std, g_mean + g_std,
        color=st["fill"], alpha=st["fill_alpha"], linewidth=0, zorder=st["zorder"],
    )
    ax.plot(
        x_full, np.full_like(x_full, g_mean, dtype=float),
        color=st["line"], linewidth=st["lw"], linestyle=st["ls"],
        label="Rule-based Greedy", zorder=st["zorder"], dash_capstyle="butt",
    )
    last_vals["Rule-based Greedy"] = g_mean
    print(f"  {'Rule-based Greedy':<36} level {g_mean:8.2f}  std {g_std:6.2f}")

    ax.set_title("Training Performance Comparison", fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("Training Epoch", fontsize=13)
    ax.set_ylabel("Reward (×10³)", fontsize=13)
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.6)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
    ax.set_xlim(int(x_full[0]), int(x_full[-1]))
    ax.legend(
        loc="lower right",
        fontsize=7.5,
        handlelength=5.5,
        handletextpad=0.6,
        labelspacing=0.3,
        borderpad=0.4,
        frameon=True,
    )

    ours = "GAT-PEARL (Ours)"
    st_ours = STYLES[ours]
    x_ours = xs[ours]
    m_ours = smooth(mats[ours].mean(axis=0))
    axins.plot(
        x_ours, m_ours,
        color=st_ours["line"], linewidth=st_ours["lw"], linestyle=st_ours["ls"],
        dash_capstyle="butt",
    )
    y0 = float(m_ours.min())
    y1 = float(m_ours.max())
    pad = 0.25
    axins.set_xlim(int(x_ours[0]), int(x_ours[-1]))
    axins.set_ylim(y0 - pad, y1 + pad)
    axins.set_xticks([0, 250, 500, 750, 1000])
    axins.set_xlabel("Training Epoch", fontsize=13)
    axins.set_ylabel("Reward (×10³)", fontsize=13)
    axins.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}"))
    axins.grid(True, linestyle=":", linewidth=0.8, alpha=0.6)
    axins.set_title("GAT-PEARL (Ours)", fontsize=14, fontweight="bold", pad=10, color=st_ours["line"])
    for spine in axins.spines.values():
        spine.set_edgecolor(st_ours["line"])
        spine.set_linewidth(1.2)
    y_lo = y0 - pad
    y_hi = y1 + pad
    ax.add_patch(Rectangle(
        (float(x_ours[0]), y_lo),
        float(x_ours[-1] - x_ours[0]),
        y_hi - y_lo,
        fill=False, edgecolor=st_ours["line"], linewidth=1.2, zorder=8,
    ))
    for y_ins, y_ax in ((1.0, y_hi), (0.0, y_lo)):
        fig.add_artist(ConnectionPatch(
            xyA=(1, y_ins), coordsA=axins.transAxes,
            xyB=(float(x_ours[0]), y_ax), coordsB=ax.transData,
            color=st_ours["line"], linewidth=1.0, clip_on=False, zorder=8,
        ))

    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, "47tasks_overall.png")
    pdf = os.path.join(OUT_DIR, "47tasks_overall.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)

    rows = [{"series": k, "last_x1e3": v} for k, v in last_vals.items()]
    rows.append({"series": "greedy_std_x1e3", "last_x1e3": g_std})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "47tasks_overall_summary.csv"), index=False)
    print(f"-> {png}")
    print(f"-> {pdf}")


if __name__ == "__main__":
    main()
