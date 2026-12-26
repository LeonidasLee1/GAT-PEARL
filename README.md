# Reproducing the GAT-PEARL fleet experiments

Run the commands below from this directory, independently of the development
repository. Use a clean Linux environment (Python 3.10).
No historical passenger records, remote services or pretrained weights are
needed to plot the bundled statistics and figures.

`Chengdu_data/` includes the 11-area travel tables, the 462-layout split,
and 10-row template fleet and order CSVs. Historical passenger records
are not included. Plotting `results/` needs none of these files.

This package covers the **principal 47-task comparison** in Section 5.2
(Results and Analysis): the overall learning curves, the nine-task figure,
and the two summary tables. The infrastructure-change diagnostic, ablation
studies and sensitivity experiments are not included.

## 1. Check the results without training

Retraining is not required to plot the bundled logs. `requirements.txt` is a
single file that also lists the training stack (`torch`, `higher`,
`tensorboard`, `tqdm`). Figure generation does not use a GPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_figures.py
```

- `reproduce_figures.py` reads `results/` and writes to `paper_figs/`.
  Scripts and data sources are in [Figures and tables](#4-figures-and-tables).
  Fonts may affect rendering, not the numerical series. Returns are in CNY;
  the tables use thousands of CNY.

## 2. Training environment

Retraining is not required to plot the bundled logs. To run the original
trainers, use a CUDA-capable build of PyTorch (tested: PyTorch 2.7.1+cu128).
`requirements.txt` already lists `torch==2.7.1`. For a CPU-only installation,
install the CPU wheel first so pip does not pull a CUDA build:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

See [Training and evaluation](#5-training-and-evaluation) for the recorded
commands. Keep `results/` as the reference. Checkpoints, replay buffers and
TensorBoard events are omitted. New runs can vary across hardware.

Layout IDs are **not** order file IDs. In the primary experiment the 462
five-station layouts are partitioned into 369 training, 46 validation (`eval`)
and 47 test tasks. A shift spans 14:00–22:00, in 32 periods of
15 one-minute intervals. Reward parameters are in `Parameters.py`.
`Simulator.py` implements the dispatch and cost accounting. Network tables
and template fleet/order CSVs are in `Chengdu_data/`. See
[Simulation inputs](#3-simulation-inputs).

For the primary comparison, the script uses available evaluation entries in
the inclusive windows 0–30 and 970–1000, averages within each seed and then
across seeds 0, 1 and 2 per task. Greedy uses one fixed result per task.
The statistical unit is a **paired layout**, not an individual seed or epoch.
The script reports sample standard deviations, normal-approximation 95%
intervals, mean paired differences, paired Cohen's d and two-sided Wilcoxon
signed-rank tests.

## 3. Simulation inputs

`Chengdu_data/` ships the 11-region network used in the manuscript: area IDs
`0..10` in `Selected_Areas.csv`, five complete directed travel matrices in
long format (`TravelDistance` in hops, `TravelTime` in minutes,
`TravelSocCost` in battery units, `TravelCost` and `TravelFare` in yuan),
and `task_split_5stations.csv` (369/46/47 train/eval/test layouts).
Travel time is hop count times 10 minutes; fare and travel cost use the
published unit rates of 1 CNY/min and 0.05 CNY/min. H3 cell IDs are not
included.

Default loaders read:

- `Chengdu_data/Cars/New_Cars_Chengdu.csv` (`id,location,battery_SOC`)
- `Chengdu_data/Orders_Medium/task_000_orders.csv`
  (`id,pickup,deliver,pickup_time,abandon_time`)

Each file has 10 template rows with area IDs in `0..10`. They follow the
same headers as the trainers. They are not the manuscript demand or fleet
instances. Historical orders, other `Orders_*` realizations, and the
empirical OD-minute distribution are not included. 


## 4. Figures and tables

```sh
python -m pip install -r requirements.txt
python reproduce_figures.py
```

Pinned versions are in `requirements.txt`. The figure scripts were also run on
Linux with Python 3.12.7. The runner needs only
`Draw_paper_figs/Results_and_analysis/` and `results/` next to it. It runs the
three principal-figure scripts sequentially and stops on the first error. No
checkpoints, GPU, display server or LaTeX installation is required.
Matplotlib uses TeX Gyre Termes with DejaVu Serif as an alternative. Font and
renderer versions may affect figure appearance.

The runner writes to `paper_figs/Results_and_analysis/`, replacing files of the
same name on subsequent runs.

- `Draw_overall_smooth.py` writes the 47-task mean trajectory and
  `47tasks_overall_summary.csv`.
- `Draw_individual_3x3.py` writes the nine-task figure.
- `tabulate_47tasks_windows.py` prints the performance and paired Wilcoxon
  tables for epochs 0–30 and 970–1000. The runner stores them as
  `47tasks_windows.tex`. Include `booktabs`, `multirow` and `threeparttable`
  when typesetting them.

Main `eval.csv` files and Greedy `seed0/*/summary.json` files are unchanged.
LIO uses `episode,R_global`. Other methods use `epoch,return`.

The three scripts write two PNGs, two PDFs, one CSV and one LaTeX file
containing two tables.

## 5. Training and evaluation

Run from this directory with the package dependencies and the bundled
`Chengdu_data/` tables. The template fleet and `task_000` order files are
enough to start a trainer; they do not reproduce the paper's 47-task
numbers. Use a fresh shell without training or data path overrides. A
CUDA GPU is recommended; `CUDA_VISIBLE_DEVICES=0` selects a device.

`results/` contains the reference outputs. New training writes to **`reruns/`**,
not `results/`. No checkpoints are distributed. Train the source model first.
Running the same job twice can overwrite files in `reruns/`. Move previous runs
aside before repeating. Plotting scripts read the reference tree.

The 47 test layouts are the `test` rows in
`Chengdu_data/task_split_5stations.csv`. Training defaults live in
`Parameters.py` and the argument parsers. `train_meta.py` is environment-driven.
Meta-training takes 2,000 outer iterations.

Examples below train one target and seed per method. Each source model is
reused across target seeds.

```bash
# Meta-training
PAR_NUM_ITERATIONS=2000 PAR_TRAIN_SAVE_FILE=seed2 python train_meta.py

# GAT-PEARL few-shot on task 389
python train_meta_fewshot.py \
  --init-from reruns/meta/seed2 --init-tag best --task-id 389 \
  --no-save-weights --rl-buffer-size 4096 --area-updates 5 \
  --central-every 3 --fix-z-after 100 --eval-every 10 \
  --save-file seed0

# Hierarchical SAC from scratch, then transfer from task 389; centralized SAC
python train_hierarchical_sac.py --epochs 2000 --save-file hsac
python train_hierarchical_sac.py --task-id 112 --epochs 2000 --no-save-weights \
  --init-from reruns/hsac/task389/seed0/hsac --init-tag 2000 \
  --save-file "single-task hsac"
python train_centralized_sac.py --task-id 112 --no-save-weights --save-file run

# Multi-layout HSAC pretraining, then adaptation
python train_hierarchical_sac_multitask.py \
  --task-split train --epochs 2000 --buffer-max-size 24000 --save-file run
python train_hierarchical_sac.py --task-id 112 \
  --init-from reruns/hsac/mt369/seed0/run/model_params \
  --save-file "multi-task hsac" --no-save-weights

# Rule-based Greedy
python eval_greedy.py --save-file run
```

- Meta-training uses seeds 0–4. Few-shot adaptation loads seed 0, tag `best`.
  Target seeds are 0, 1 and 2. Most adaptations run 1,000 epochs. The recorded
  seed-0 extension to 2,000 epochs covers 23 tasks. Use only the matching
  evaluation horizon when comparing curves.
- `hsac`, `single-task hsac` and `csac` run 2,000 epochs. `single-task hsac`
  requires the seed-0 `hsac` model at tag `2000` from task 389. `multitask`
  cycles over the 369 training layouts for 2,000 epochs. `multi-task hsac` uses
  its seed-0 `best` checkpoint for 1,000 epochs.
- Greedy runs window 0 with seed 0 and charging score 15. It needs no weights.

Out of respect for the original authors' wishes regarding code redistribution,
the source code of LIO-BC is not included. The bundled `results/lio/` evaluation
logs are provided to regenerate the published LIO-BC curves and tables.

## License

This repository is released under the [MIT License](LICENSE).
The bundled `results/lio/` logs are evaluation outputs only. LIO-BC source
code is not included.
