"""47 test task 窗口均值表与 Wilcoxon：Early epoch 0–30，Late epoch 970–1000。

用法（仓库根目录）：
  python Draw_paper_figs/Results_and_analysis/tabulate_47tasks_windows.py
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEEDS = (0, 1, 2)
N_TASKS = 47
EARLY = (0, 30)
LATE = (970, 1000)
Z = 1.96
GREEDY_MATCH_Q = 30
GREEDY_CHARGE_Q = 15.0
GREEDY_RELOC = 0.0


def task_ids():
    ids = []
    for d in glob.glob(os.path.join(ROOT, "results", "fewshot", "meta", "task*")):
        ids.append(int(re.search(r"task(\d+)$", os.path.basename(d)).group(1)))
    if len(ids) != N_TASKS:
        raise ValueError(f"fewshot/meta 应有 {N_TASKS} 个 task，实际 {len(ids)}")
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


def window_mean(s, lo, hi):
    idx = [int(x) for x in s.index if lo <= int(x) <= hi]
    if not idx:
        raise ValueError(f"窗口 [{lo},{hi}] 无点, index={int(s.index.min())}..{int(s.index.max())}")
    return float(s.loc[idx].mean())


def csac_eval_path(tid, seed):
    parent = os.path.join(ROOT, "results", "csac", f"task{tid}", f"seed{seed}")
    direct = os.path.join(parent, "eval.csv")
    nested = sorted(glob.glob(os.path.join(parent, "*", "eval.csv")))
    if os.path.isfile(direct) and nested:
        raise ValueError(f"{parent} 同时有直下 eval.csv 和子目录 eval.csv")
    if os.path.isfile(direct):
        return direct
    if len(nested) != 1:
        raise FileNotFoundError(f"{parent} 应恰好 1 个 eval.csv，实际 {len(nested)}")
    return nested[0]


def greedy_value(tid):
    pattern = os.path.join(ROOT, "results", "greedy", f"task{tid}", "seed0", "*", "summary.json")
    hits = []
    for sj in sorted(glob.glob(pattern)):
        meta = json.load(open(sj))
        if meta["match_q"] != GREEDY_MATCH_Q:
            raise ValueError(f"{sj} match_q={meta['match_q']}")
        if float(meta["reloc"]) != GREEDY_RELOC:
            raise ValueError(f"{sj} reloc={meta['reloc']}")
        if abs(float(meta["charge_q"]) - GREEDY_CHARGE_Q) > 1e-9:
            raise ValueError(f"{sj} charge_q={meta['charge_q']}")
        hits.append(float(meta["windows"][0]["R"]))
    if len(hits) != 1:
        raise ValueError(f"task{tid} greedy 应恰好 1 条，实际 {len(hits)}")
    return hits[0]


def task_window_array(tasks, path_fn, xcol, ycol, seeds, lo, hi):
    vals = []
    for tid in tasks:
        curves = []
        for seed in seeds:
            path = path_fn(tid, seed)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            curves.append(window_mean(load_series(path, xcol, ycol), lo, hi))
        vals.append(float(np.mean(curves)))
    return np.array(vals, dtype=float)


def summarize(arr_x1e3):
    mean = float(arr_x1e3.mean())
    std = float(arr_x1e3.std(ddof=1))
    half = Z * std / np.sqrt(len(arr_x1e3))
    return mean, std, mean - half, mean + half


def fmt_ms(mean, std, bold):
    body = f"{mean:.2f} \\pm {std:.2f}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def fmt_ci(lo, hi):
    return f"$[{lo:.2f},\\,{hi:.2f}]$"


def fmt_signed(x):
    return f"${x:+.2f}$"


def fmt_p(p):
    if p < 0.001:
        return r"$<$0.001"
    return f"${p:.3f}$"


def paired_stats(ours, other):
    diff = ours - other
    delta = float(diff.mean())
    d = delta / float(diff.std(ddof=1))
    p = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    return delta, d, p


def main():
    os.chdir(ROOT)
    tasks = task_ids()

    def fewshot_fn(tid, seed):
        return os.path.join(ROOT, "results", "fewshot", "meta", f"task{tid}", f"seed{seed}", "eval.csv")

    def warm_fn(tid, seed):
        return os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "single-task hsac", "eval.csv")

    def mt369_fn(tid, seed):
        return os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "multi-task hsac", "eval.csv")

    def hsac_fn(tid, seed):
        return os.path.join(ROOT, "results", "hsac", f"task{tid}", f"seed{seed}", "hsac", "eval.csv")

    def lio_fn(tid, seed):
        return os.path.join(ROOT, "results", "lio", f"task{tid}", f"seed{seed}", "eval.csv")

    specs = [
        ("GAT-PEARL (Ours)", fewshot_fn, "epoch", "return", SEEDS),
        ("Single-task hierarchical SAC Few-Shot Learning", warm_fn, "epoch", "return", SEEDS),
        ("Multi-task hierarchical SAC Few-Shot Learning", mt369_fn, "epoch", "return", SEEDS),
        ("Hierarchical SAC", hsac_fn, "epoch", "return", SEEDS),
        ("Centralized SAC", csac_eval_path, "epoch", "return", SEEDS),
        ("LIO-BC", lio_fn, "episode", "R_global", SEEDS),
    ]

    arrays = {}
    rows = []
    for name, fn, xcol, ycol, seeds in specs:
        rec = {"name": name}
        arrays[name] = {}
        for tag, (lo, hi) in (("early", EARLY), ("late", LATE)):
            arr = task_window_array(tasks, fn, xcol, ycol, seeds, lo, hi) / 1000.0
            arrays[name][tag] = arr
            rec[tag] = summarize(arr)
        rows.append(rec)

    g = np.array([greedy_value(tid) for tid in tasks], dtype=float) / 1000.0
    gstat = summarize(g)
    arrays["Rule-based Greedy"] = {"early": g, "late": g}
    rows.append({"name": "Rule-based Greedy", "early": gstat, "late": gstat})

    best_e = max(r["early"][0] for r in rows)
    best_l = max(r["late"][0] for r in rows)

    print(
        r"""\begin{table}[htbp]
  \centering
  \caption{Performance comparison across 47 test tasks (Reward, $\times 10^3$ CNY).}
  \label{tab:performance_comparison}
  \begin{threeparttable}
    \begin{tabular}{l cc cc}
      \toprule
      \multirow{2}{*}{Algorithm} & \multicolumn{2}{c}{Early (epoch 0--30)} & \multicolumn{2}{c}{Late (epoch 970--1000)} \\
      \cmidrule(lr){2-3} \cmidrule(lr){4-5}
       & Mean $\pm$ Std & 95\% CI & Mean $\pm$ Std & 95\% CI \\
      \midrule"""
    )
    for r in rows:
        e, l = r["early"], r["late"]
        be = abs(e[0] - best_e) < 1e-12
        bl = abs(l[0] - best_l) < 1e-12
        print(
            f"      {r['name']} & {fmt_ms(e[0], e[1], be)} & {fmt_ci(e[2], e[3])} "
            f"& {fmt_ms(l[0], l[1], bl)} & {fmt_ci(l[2], l[3])} \\\\"
        )
    print(
        r"""      \bottomrule
    \end{tabular}
  \end{threeparttable}
\end{table}"""
    )

    ours_name = "GAT-PEARL (Ours)"
    baselines = [r["name"] for r in rows if r["name"] != ours_name]
    print()
    print(
        r"""\begin{table}[htbp]
  \centering
  \caption{Wilcoxon signed-rank test: GAT-PEARL vs.\ baselines (paired across tasks).}
  \label{tab:wilcoxon}
  \begin{threeparttable}
    \begin{tabular}{l cc cc cc}
      \toprule
      \multirow{2}{*}{Comparison} & \multicolumn{3}{c}{Early (epoch 0--30)} & \multicolumn{3}{c}{Late (epoch 970--1000)} \\
      \cmidrule(lr){2-4} \cmidrule(lr){5-7}
       & $\Delta$ & Cohen's $d$ & $p$ & $\Delta$ & Cohen's $d$ & $p$ \\
      \midrule"""
    )
    for name in baselines:
        e = paired_stats(arrays[ours_name]["early"], arrays[name]["early"])
        l = paired_stats(arrays[ours_name]["late"], arrays[name]["late"])
        print(
            f"      vs {name} & {fmt_signed(e[0])} & {fmt_signed(e[1])} & {fmt_p(e[2])} "
            f"& {fmt_signed(l[0])} & {fmt_signed(l[1])} & {fmt_p(l[2])} \\\\"
        )
    print(
        r"""      \bottomrule
    \end{tabular}
  \end{threeparttable}
\end{table}"""
    )


if __name__ == "__main__":
    main()
