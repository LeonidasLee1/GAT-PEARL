"""
Greedy baseline：与 HSAC/CSAC 同一套 PeriodSimulation_Heuristic。
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import os
from pathlib import Path

import numpy as np

from Class.Set import Operation_Action
from Loaddata import DataPaths, LoadData
from Parameters import Parameters_PEARL
from seed_utils import set_global_seed
from Simulator import PeriodSimulation_Heuristic, par_cd
from utils import nearest_charging_from_task

CARS_CSV = Path(os.environ.get("CARS_CSV", "Chengdu_data/Cars/New_Cars_Chengdu.csv"))
SPLIT_CSV = Path("Chengdu_data/task_split_5stations.csv")
par_pearl = Parameters_PEARL()
SCORE_MAX = 2 * par_pearl.max_action
CHARGE_Q_NEUTRAL = par_pearl.max_action
CHARGE_Q_LOW_DEFAULT = CHARGE_Q_NEUTRAL
CHARGE_Q_HIGH_DEFAULT = CHARGE_Q_NEUTRAL
N_AREAS = par_cd.num_areas

CSV_FIELDS = [
    "window", "orders_file", "task_id", "seed",
    "match_q", "charge_q", "charge_q_low", "charge_q_high", "reloc",
    "R", "order", "relocation", "charge", "wait", "abandon",
    "served", "abandoned", "n_orders", "fulfillment",
    "init_soc_mean", "soc_mean", "soc_median", "n_soc_lt5", "n_soc_lt10",
    "n_charged", "n_charge_events",
    "charge_count", "forced_charge_count", "voluntary_charge_count",
    "soc_delivered", "charge_minutes", "reloc_executed", "stranded_cars",
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Greedy baseline（PeriodSimulation_Heuristic 配额角点）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--match-q", type=float, default=SCORE_MAX,
                   help="matching origin")
    p.add_argument("--charge-q", type=float, default=None,
                   help="高低电量桶共用的 charging origin；给出则覆盖 --charge-q-low/high")
    p.add_argument("--charge-q-low", type=float, default=CHARGE_Q_LOW_DEFAULT,
                   help="低电量桶 charging origin")
    p.add_argument("--charge-q-high", type=float, default=CHARGE_Q_HIGH_DEFAULT,
                   help="高电量桶 charging origin")
    p.add_argument("--reloc", type=float, default=0.0,
                   help="relocation origin")
    p.add_argument("--task-id", type=int, default=389, help="任务 id")
    p.add_argument("--task-ids", type=int, nargs="+", default=None,
                   help="显式任务列表，覆盖 --task-id")
    p.add_argument("--test-split", action="store_true",
                   help="使用划分表中 split 为 test 的任务")
    p.add_argument("--split-csv", default=str(SPLIT_CSV), help="任务划分 CSV")
    p.add_argument("--orders-scenario", default="Medium", help="订单场景")
    p.add_argument("--orders-file", type=int, default=0,
                   help="起始订单文件编号")
    p.add_argument("--windows", type=int, default=1, help="连续班次数量")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="多个随机种子，覆盖 --seed")
    p.add_argument("--exp-name", default="greedy", help="结果根目录名")
    p.add_argument("--save-file", default=None, help="产物目录名")
    p.add_argument("--cars-csv", default=str(CARS_CSV), help="车辆 CSV")
    p.add_argument("--csv", default=None, help="每窗指标 CSV 路径")
    p.add_argument("--json", default=None, help="汇总 JSON 路径")
    return p


def load_test_tasks(path: str) -> list[int]:
    tasks = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                tasks.append(int(row["task_id"]))
    if not tasks:
        raise ValueError(f"{path} 里没有 split==test 的任务")
    return tasks


def resolve_tasks(args) -> list[int]:
    if args.test_split and args.task_ids is not None:
        raise ValueError("--test-split 和 --task-ids 不能同时用")
    if args.test_split:
        return load_test_tasks(args.split_csv)
    if args.task_ids is not None:
        return list(args.task_ids)
    return [args.task_id]


def run_dir(exp_name: str, task_id: int, seed: int, save_file: str) -> Path:
    return Path("reruns") / exp_name / f"task{task_id}" / f"seed{seed}" / save_file


def build_task(task_id: int) -> list:
    if not 0 <= task_id < len(par_cd.tasks):
        raise IndexError(f"--task-id {task_id} 超出布局范围 [0, {len(par_cd.tasks)})")
    return copy.deepcopy(par_cd.tasks[task_id])


def advance_idle_cars(cars, period) -> None:
    for car in cars:
        if car.state == 0 and period[0] <= car.timeline < period[1]:
            car.timeline = period[1]


def fleet_soc(cars) -> dict:
    socs = np.array([c.battery_SOC for c in cars], dtype=float)
    return dict(
        soc_mean=float(socs.mean()),
        soc_median=float(np.median(socs)),
        n_soc_lt5=int((socs < 5).sum()),
        n_soc_lt10=int((socs < 10).sum()),
        n_charged=sum(1 for c in cars if c.charge_time_list),
        n_charge_events=sum(len(c.charge_time_list) for c in cars),
    )


def reset_for_next_window(cars) -> None:
    for car in cars:
        car.timeline = 0
        car.state = 0
        car.charging_operation = None
        car.charging_start_soc = None
        car.charging_start_time = None
        car.charge_decision_area = None
        car.charge_forced = False
        car.reloc_cost_pending = None
        car.charging_waiting_time = 0


def episode_return(components: dict) -> float:
    return (
        components["order"]
        - components["relocation"]
        - components["charge"]
        - components["wait"]
        - components["abandon"]
    )


def neutral_central_action() -> dict:
    return dict(
        delta=np.zeros(N_AREAS),
        q=np.ones(N_AREAS),
        p=np.zeros(N_AREAS),
    )


def resolve_charge_qs(args) -> tuple[float, float]:
    if args.charge_q is not None:
        return args.charge_q, args.charge_q
    return args.charge_q_low, args.charge_q_high


def make_corner_ops(match_q: float, charge_q_low: float, charge_q_high: float, reloc: float) -> list:
    out = []
    for _ in range(N_AREAS):
        oa = Operation_Action()
        oa.low_SOC_matching["origin"] = np.full(N_AREAS, match_q, dtype=float)
        oa.high_SOC_matching["origin"] = np.full(N_AREAS, match_q, dtype=float)
        oa.low_SOC_charging["origin"] = np.full(N_AREAS, charge_q_low, dtype=float)
        oa.high_SOC_charging["origin"] = np.full(N_AREAS, charge_q_high, dtype=float)
        oa.low_SOC_relocation["origin"] = np.full(N_AREAS, reloc, dtype=float)
        oa.high_SOC_relocation["origin"] = np.full(N_AREAS, reloc, dtype=float)
        oa.low_SOC_matching["dynamic"] = np.zeros(N_AREAS, dtype=float)
        oa.high_SOC_matching["dynamic"] = np.zeros(N_AREAS, dtype=float)
        oa.low_SOC_charging["dynamic"] = np.zeros(N_AREAS, dtype=float)
        oa.high_SOC_charging["dynamic"] = np.zeros(N_AREAS, dtype=float)
        oa.low_SOC_relocation["dynamic"] = np.zeros(N_AREAS, dtype=float)
        oa.high_SOC_relocation["dynamic"] = np.zeros(N_AREAS, dtype=float)
        out.append(oa)
    return out


def load_hsac_orders(orders_file: int, scenario: str):
    if "PAR_DATA_ROOT" in os.environ:
        orders_dir = Path(os.environ["ORDERS_DIR"])
    else:
        orders_dir = Path(f"Chengdu_data/Orders_{scenario}")
    paths = DataPaths(orders=orders_dir / f"task_{int(orders_file):03d}_orders.csv")
    return LoadData(paths).to_order_objects()


def load_hsac_cars(cars_csv: str):
    return LoadData(DataPaths(cars=Path(cars_csv))).to_car_objects()


def empty_flow() -> dict:
    return dict(
        charge_count=0, forced_charge_count=0, voluntary_charge_count=0,
        order_count=0, abandon_count=0, soc_delivered=0.0, charge_minutes=0.0,
        reloc_executed=0,
    )


def summarize_window(orders, cars, components, flow, stranded_cars) -> dict:
    n_orders = len(orders)
    served = sum(1 for o in orders if o.pickup_flag == 1)
    abandoned = sum(1 for o in orders if o.abandon_flag == 1)
    return dict(
        R=episode_return(components),
        served=served,
        abandoned=abandoned,
        n_orders=n_orders,
        fulfillment=served / n_orders,
        stranded_cars=stranded_cars,
        **components,
        **flow,
        **fleet_soc(cars),
    )


def run_window(orders, cars, task, match_q: float, charge_q_low: float, charge_q_high: float, reloc: float) -> dict:
    task = copy.deepcopy(task)
    stations, nearest_soc, nearest_pos = nearest_charging_from_task(task)
    central = neutral_central_action()
    components = dict(order=0.0, relocation=0.0, charge=0.0, wait=0.0, abandon=0.0)
    flow = empty_flow()
    stranded_cars = 0
    for pi, period in enumerate(par_cd.Periods):
        ops = make_corner_ops(match_q, charge_q_low, charge_q_high, reloc)
        _, _, _, comp, _, metrics = PeriodSimulation_Heuristic(
            orders, cars, period, pi, ops,
            stations, nearest_soc, nearest_pos, task, central,
        )
        for k in components:
            components[k] += comp[k]
        for k in flow:
            flow[k] += metrics[k]
        stranded_cars = metrics["stranded_cars"]
        advance_idle_cars(cars, period)
    return summarize_window(orders, cars, components, flow, stranded_cars)


def run_greedy(
    *,
    task_id: int,
    match_q: float,
    charge_q_low: float,
    charge_q_high: float,
    reloc: float,
    orders_scenario: str,
    orders_file: int,
    windows: int,
    seed: int,
    cars_csv: str,
) -> list[dict]:
    if windows < 1:
        raise ValueError(f"--windows 必须 ≥ 1，收到 {windows}")
    set_global_seed(seed)
    task = build_task(task_id)
    cars = load_hsac_cars(cars_csv)
    init_soc = fleet_soc(cars)
    rows = []
    for w in range(windows):
        if w > 0:
            reset_for_next_window(cars)
        orders = load_hsac_orders(orders_file + w, orders_scenario)
        row = run_window(orders, cars, task, match_q, charge_q_low, charge_q_high, reloc)
        row["window"] = w
        row["orders_file"] = orders_file + w
        row["init_soc_mean"] = init_soc["soc_mean"] if w == 0 else rows[w - 1]["soc_mean"]
        rows.append(row)
    return rows


def print_table(rows: list[dict], args, charge_q_low: float, charge_q_high: float) -> None:
    print(
        f"task={args.task_id}  central=(δ=0,q=1,p=0)  match_q={args.match_q:g}  "
        f"charge_low={charge_q_low:g}  charge_high={charge_q_high:g}  reloc={args.reloc:g}  "
        f"seed={args.seed}  scenario={args.orders_scenario}  "
        f"(tanh match={args.match_q / par_pearl.max_action - 1:+g} "
        f"charge_low={charge_q_low / par_pearl.max_action - 1:+g} "
        f"charge_high={charge_q_high / par_pearl.max_action - 1:+g} "
        f"reloc={args.reloc / par_pearl.max_action - 1:+g})"
    )
    hdr = (
        f"{'win':>4}{'R':>10}{'order':>10}{'charge':>9}{'wait':>8}"
        f"{'abandon':>9}{'served':>8}{'fulf':>8}"
        f"{'soc0':>8}{'socT':>8}{'<5':>5}{'charged':>8}"
    )
    print(hdr)
    for row in rows:
        print(
            f"{row['window']:>4}"
            f"{row['R']:>10.0f}{row['order']:>10.0f}{row['charge']:>9.0f}"
            f"{row['wait']:>8.0f}{row['abandon']:>9.0f}"
            f"{row['served']:>8}{row['fulfillment']:>7.1%}"
            f"{row['init_soc_mean']:>8.1f}{row['soc_mean']:>8.1f}"
            f"{row['n_soc_lt5']:>5}{row['n_charged']:>8}"
        )
    if len(rows) > 1:
        print(
            f"{'SUM':>4}{sum(r['R'] for r in rows):>10.0f}"
            f"{sum(r['order'] for r in rows):>10.0f}"
            f"{sum(r['charge'] for r in rows):>9.0f}"
            f"{sum(r['wait'] for r in rows):>8.0f}"
            f"{sum(r['abandon'] for r in rows):>9.0f}"
            f"{sum(r['served'] for r in rows):>8}"
            f"{sum(r['served'] for r in rows) / sum(r['n_orders'] for r in rows):>7.1%}"
            f"{rows[0]['init_soc_mean']:>8.1f}{rows[-1]['soc_mean']:>8.1f}"
            f"{rows[-1]['n_soc_lt5']:>5}{rows[-1]['n_charged']:>8}"
        )


def row_record(row: dict, args, task_id: int, seed: int, charge_q_low: float, charge_q_high: float) -> dict:
    out = {k: row[k] for k in CSV_FIELDS if k in row}
    out.update(
        task_id=task_id,
        seed=seed,
        match_q=args.match_q,
        charge_q=charge_q_low if charge_q_low == charge_q_high else "",
        charge_q_low=charge_q_low,
        charge_q_high=charge_q_high,
        reloc=args.reloc,
    )
    return out


def write_csv(path: str | Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(records)


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def summary_payload(args, task_id: int, seed: int, rows: list[dict], charge_q_low: float, charge_q_high: float) -> dict:
    return dict(
        match_q=args.match_q,
        charge_q=charge_q_low if charge_q_low == charge_q_high else None,
        charge_q_low=charge_q_low,
        charge_q_high=charge_q_high,
        reloc=args.reloc,
        central=dict(delta=0.0, q=1.0, p=0.0),
        task_id=task_id,
        seed=seed,
        windows=rows,
    )


def main() -> None:
    args = build_parser().parse_args()
    tasks = resolve_tasks(args)
    seeds = list(args.seeds) if args.seeds is not None else [args.seed]
    sweep = len(tasks) * len(seeds) > 1
    save_file = args.save_file
    if save_file is None and sweep:
        save_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    charge_q_low, charge_q_high = resolve_charge_qs(args)
    all_records = []
    n_jobs = len(tasks) * len(seeds)
    job = 0
    for task_id in tasks:
        for seed in seeds:
            job += 1
            args.task_id = task_id
            args.seed = seed
            rows = run_greedy(
                task_id=task_id,
                match_q=args.match_q,
                charge_q_low=charge_q_low,
                charge_q_high=charge_q_high,
                reloc=args.reloc,
                orders_scenario=args.orders_scenario,
                orders_file=args.orders_file,
                windows=args.windows,
                seed=seed,
                cars_csv=args.cars_csv,
            )
            print(f"[{job}/{n_jobs}] task={task_id} seed={seed}")
            print_table(rows, args, charge_q_low, charge_q_high)
            records = [row_record(r, args, task_id, seed, charge_q_low, charge_q_high) for r in rows]
            all_records.extend(records)
            if save_file is not None:
                out = run_dir(args.exp_name, task_id, seed, save_file)
                write_csv(out / "window.csv", records)
                write_json(out / "summary.json", summary_payload(args, task_id, seed, rows, charge_q_low, charge_q_high))
            if args.csv is not None and not sweep:
                write_csv(args.csv, records)
                print(f"csv -> {args.csv}")
            if args.json is not None and not sweep:
                payload = summary_payload(args, task_id, seed, rows, charge_q_low, charge_q_high)
                payload["args"] = vars(args)
                write_json(args.json, payload)
                print(f"json -> {args.json}")

    if save_file is not None:
        log_dir = Path("reruns") / args.exp_name / "_logs" / save_file
        write_csv(log_dir / "all.csv", all_records)
        write_csv(Path("reruns") / args.exp_name / "all.csv", all_records)
        print(f"all.csv -> {log_dir / 'all.csv'}")


if __name__ == "__main__":
    main()
