import contextlib
import csv
import datetime
import json
import random
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_NO_CUDA_MEMORY_CACHING", "0")
os.environ.setdefault("AREA_LOG_SIG_MIN", "-20")
os.environ.setdefault("AREA_LOG_SIG_MAX", "2")

import torch
torch.autograd.set_detect_anomaly(os.environ.get("TORCH_DETECT_ANOMALY", "0") == "1")
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp
import numpy as np
import torch.optim as optim
import copy
import math
import itertools
from Parameters import Parameters_CD, Parameters_PEARL
from pearl.algorithm.meta_learner import (
    MetaLearner,
    eval_modules,
    update_best_eval_score,
    decide_ckpt_writes,
    result_dir_for,
)
from pearl.algorithm.sac import SAC
from pearl.algorithm.sac import par_pearl as sac_par_pearl
from Class.Set import Operation_Action
from Generate_Data.Generate_Chengdu_Order import Import_Orders_Chengdu_New
from Generate_Data.Generate_Chengdu_Car import Import_Cars_Chengdu
from Simulator import get_observation, PeriodSimulation_Heuristic, get_adj, get_global_observation
from utils import nearest_charging_from_task
from pearl.algorithm.central_agent import CentralAgent, central_ckpt_path
from pearl.algorithm.buffers import (
    MultiTaskReplayBuffer,
    MultiTaskSharedGraphReplayBuffer,
    SharedGraphEncoderStore,
    evict_lru_task_buffers,
)
from task_sampler import sample_train_test_tasks
from gpu_picker import pick_gpu
from Loaddata import LoadData
from seed_utils import set_global_seed

par_cd = Parameters_CD()
par_pearl = Parameters_PEARL()

filename = os.path.basename(__file__)
name_str = os.path.splitext(filename)[0]
par_pearl.save_exp_name = name_str.split("_")[-1]

R_global_ratio = par_pearl.reward_norm_ratio
CARS_CSV = os.environ["CARS_CSV"] if "CARS_CSV" in os.environ else "Chengdu_data/Cars/New_Cars_Chengdu.csv"
ORDERS_SCENARIO = os.environ["ORDERS_SCENARIO"] if "ORDERS_SCENARIO" in os.environ else "Medium"
TEST_TASK_OVERRIDE = None
TEST_LAYOUT_META = None
NO_SAVE_WEIGHTS = os.environ.get("PAR_NO_SAVE_WEIGHTS") == "1"
central_ratio = par_pearl.reward_norm_ratio
area_reward_scale = float(os.environ.get("AREA_REWARD_SCALE", 30.0))
area_ratio = (
    R_global_ratio / max(1, par_cd.num_areas) if par_pearl.area_reward_rescale else R_global_ratio
) / area_reward_scale

AREA_ALPHA_INIT = float(os.environ.get("AREA_ALPHA_INIT", 0.01))
AREA_ALPHA_LR = float(os.environ.get("AREA_ALPHA_LR", 3e-3))

CENTRAL_ALPHA_INIT = float(os.environ.get("CENTRAL_ALPHA_INIT", 5e-4))
CENTRAL_ALPHA_LR = float(os.environ.get("CENTRAL_ALPHA_LR", 3e-3))

def cars_csv_for(scenario: str) -> str:
    if scenario == "Medium":
        return "Chengdu_data/Cars/New_Cars_Chengdu.csv"
    return f"Chengdu_data/Cars/New_Cars_Chengdu_{scenario}.csv"


def orders_dir_for(scenario: str) -> str:
    if "ORDERS_DIR" in os.environ:
        return os.environ["ORDERS_DIR"]
    return f"Chengdu_data/Orders_{scenario}"


def set_station_piles(task, piles: int):
    """把每个有站区域的桩数改成 piles，开局占用清零。无站区域保持 [0, 0, 0]。"""
    if piles < 1:
        raise ValueError(f"piles 必须 >= 1，收到 {piles}")
    out = copy.deepcopy(task)
    n_stations = 0
    for cell in out:
        if cell[0] > 0:
            cell[1] = int(piles)
            cell[2] = 0
            n_stations += 1
    if n_stations == 0:
        raise ValueError("布局没有任何充电站，无法设置 piles")
    return out


def build_task_from_stations(station_ids, piles: int):
    """只在给定下标放站，每个站 piles 桩、占用 0。其余区域 [0, 0, 0]。"""
    if piles < 1:
        raise ValueError(f"piles 必须 >= 1，收到 {piles}")
    n_areas = par_cd.num_areas
    seen = set()
    for i in station_ids:
        if not 0 <= i < n_areas:
            raise ValueError(f"有站区域下标 {i} 超出 [0, {n_areas})")
        if i in seen:
            raise ValueError(f"有站区域下标重复: {station_ids}")
        seen.add(i)
    task = [[0, 0, 0] for _ in range(n_areas)]
    for i in station_ids:
        task[i] = [1, int(piles), 0]
    return task


def install_test_layouts(layouts, metas):
    global TEST_TASK_OVERRIDE, TEST_LAYOUT_META
    ids = []
    recorded = []
    for layout, meta in zip(layouts, metas, strict=True):
        task_id = len(par_cd.tasks)
        par_cd.tasks.append(copy.deepcopy(layout))
        ids.append(task_id)
        item = dict(meta)
        item["task_id"] = task_id
        recorded.append(item)
    TEST_TASK_OVERRIDE = ids
    TEST_LAYOUT_META = recorded
    return ids


def resolve_orders_file_id(iteration, orders_file_id=None):
    if orders_file_id is not None:
        return int(orders_file_id) % par_pearl.train_orders_file_mod
    return int(iteration) % par_pearl.train_orders_file_mod

N_EVAL_RUNS = 3
_PERIOD_METRICS_HEADER = [
    "task", "epoch", "period",
    "wait_time", "charge_count", "order_count", "order_charge_ratio",
    "R_order", "R_charge", "R_relocation", "R_wait", "R_abandon",
]


def _init_period_metrics_csv(result_path: str, task_ids, prefix: str = ""):
    paths = []
    for task_index in task_ids:
        csv_path = os.path.join(
            result_path, f"detailed_period_metrics_{prefix}task_{task_index}.csv"
        )
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(_PERIOD_METRICS_HEADER)
        paths.append(csv_path)
    return paths


@contextlib.contextmanager
def deterministic_eval_rng(seed: int):
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    cudnn_det = torch.backends.cudnn.deterministic
    cudnn_bench = torch.backends.cudnn.benchmark
    set_global_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        torch.cuda.set_rng_state_all(cuda_state)
        torch.backends.cudnn.deterministic = cudnn_det
        torch.backends.cudnn.benchmark = cudnn_bench


def _append_period_metrics_csv(csv_paths, period_metrics_list, n_runs: int) -> None:
    for path_index, csv_path in enumerate(csv_paths):
        last_run = path_index * n_runs + n_runs - 1
        with open(csv_path, "a", newline="") as f:
            writer_detail = csv.writer(f)
            for pm in period_metrics_list[last_run]:
                writer_detail.writerow([
                    pm["task"],
                    pm["epoch"],
                    pm["period_index"],
                    f"{pm['wait_time']:.2f}",
                    pm["charge_count"],
                    pm["order_count"],
                    f"{pm['order_charge_ratio']:.2f}",
                    f"{pm['R_order']:.2f}",
                    f"{pm['R_charge']:.2f}",
                    f"{pm['R_relocation']:.2f}",
                    f"{pm['R_wait']:.2f}",
                    f"{pm['R_abandon']:.2f}",
                ])

_loader_for_travel = LoadData()
TravelDisMat, TravelSocCostMat, TravelTimeMat, TravelFareMat, TravelCostMat = _loader_for_travel.build_travel_matrices(
    area_order=par_cd.Areas,
)
par_cd.TravelDisMat = TravelDisMat
par_cd.TravelSocCostMat = TravelSocCostMat
par_cd.TravelTimeMat = TravelTimeMat
par_cd.TravelFareMat = TravelFareMat
par_cd.TravelCostMat = TravelCostMat

device = pick_gpu(
    headroom_mb=int(os.environ.get("TRAIN_META_GPU_HEADROOM_MB") or 5000),
    max_wait_seconds=300,
)


def rollout(iteration, cur_iters, task_index, accum_context, meta_learner_list, central_agent, scene_seed=None, orders_file_id=None, deterministic=False):
    _cur_obs = [[] for _ in range(par_cd.num_areas)]
    _actions = [[] for _ in range(par_cd.num_areas)]
    _rewards = [[] for _ in range(par_cd.num_areas)]
    _order_rewards = [[] for _ in range(par_cd.num_areas)]
    _relocation_costs = [[] for _ in range(par_cd.num_areas)]
    _charge_costs = [[] for _ in range(par_cd.num_areas)]
    _wait_costs = [[] for _ in range(par_cd.num_areas)]
    _abandon_costs = [[] for _ in range(par_cd.num_areas)]
    _next_obs = [[] for _ in range(par_cd.num_areas)]
    _dones = [[] for _ in range(par_cd.num_areas)]
    _infos = [[] for _ in range(par_cd.num_areas)]
    _adj = [[] for _ in range(par_cd.num_areas)]
    _next_adj = [[] for _ in range(par_cd.num_areas)]

    Orders = Import_Orders_Chengdu_New(
        scenario=ORDERS_SCENARIO,
        file_id=resolve_orders_file_id(iteration, orders_file_id),
    )
    Cars = Import_Cars_Chengdu(path=CARS_CSV)

    new_task = copy.deepcopy(par_cd.tasks[task_index])

    charging_station_position, nearest_charging_SOC_Cost, nearest_charging_position = nearest_charging_from_task(new_task)

    R_comp_accum = {"order": 0.0, "relocation": 0.0, "charge": 0.0, "wait": 0.0, "abandon": 0.0}
    period_metrics_list = []
    central_agent_transitions = []

    for period_index, period in enumerate(par_cd.Periods):
        print(f"period:{period}")

        current_global_obs = get_global_observation(Orders, Cars, period, new_task)
        a_central = central_agent.select_action(current_global_obs, eval_mode=deterministic)
        obs = get_observation(new_task, Orders, Cars, period, period_index, a_central) / 50.0
        adj = get_adj(new_task)
        joint_action_list = []
        operation_action_list = []
        for area_index, area in enumerate(par_cd.Areas):
            action = meta_learner_list[area_index].agent.get_action(obs, adj)
            joint_action_list.append(action)
            new_action = (action + 1) * par_pearl.max_action

            operation_action = Operation_Action()
            operation_action.low_SOC_matching['origin'] = new_action[0:par_cd.num_areas]
            operation_action.low_SOC_relocation['origin'] = new_action[par_cd.num_areas:2 * par_cd.num_areas]
            operation_action.low_SOC_charging['origin'] = new_action[2 * par_cd.num_areas:3 * par_cd.num_areas]
            operation_action.high_SOC_matching['origin'] = new_action[3 * par_cd.num_areas:4 * par_cd.num_areas]
            operation_action.high_SOC_relocation['origin'] = new_action[4 * par_cd.num_areas:5 * par_cd.num_areas]
            operation_action.high_SOC_charging['origin'] = new_action[5 * par_cd.num_areas:6 * par_cd.num_areas]

            operation_action.low_SOC_matching['dynamic'] = np.zeros(par_cd.num_areas)
            operation_action.low_SOC_relocation['dynamic'] = np.zeros(par_cd.num_areas)
            operation_action.low_SOC_charging['dynamic'] = np.zeros(par_cd.num_areas)
            operation_action.high_SOC_matching['dynamic'] = np.zeros(par_cd.num_areas)
            operation_action.high_SOC_relocation['dynamic'] = np.zeros(par_cd.num_areas)
            operation_action.high_SOC_charging['dynamic'] = np.zeros(par_cd.num_areas)

            operation_action_list.append(operation_action)

        R_global, R_list, penalty, R_components, R_components_list, metrics = PeriodSimulation_Heuristic(Orders, Cars, period, period_index, operation_action_list,
                                                                         charging_station_position, nearest_charging_SOC_Cost, nearest_charging_position, new_task, central_action=a_central)
        is_last_period = period_index == len(par_cd.Periods) - 1
        period_hi = period[1] + 1 if is_last_period else period[1]
        period_orders = [
            o for o in Orders
            if period[0] <= o.pickup_time_waiting < period_hi
        ]
        occupancy_by_area = {}
        for area in charging_station_position:
            idx = par_cd.Areas.index(area)
            occupancy_by_area[int(area)] = new_task[idx][2] / new_task[idx][1]
        current_period_data = {
            'task': task_index,
            "epoch": iteration,
            "period_index": period_index,
            "wait_time": metrics["wait_time"],
            "charge_count": metrics["charge_count"],
            "order_count": metrics["order_count"],
            "order_charge_ratio": metrics["order_charge_ratio"],
            "R_order": R_components["order"],
            "R_charge": R_components["charge"],
            "R_relocation": R_components["relocation"],
            "R_wait": R_components["wait"],
            "R_abandon": R_components["abandon"],
            "R_global": R_global,
            "penalty": float(penalty),
            "n_orders": len(Orders),
            "abandon_count": metrics["abandon_count"],
            "total_orders": len(period_orders),
            "served_orders": sum(1 for o in period_orders if o.pickup_flag),
            "abandoned_orders": sum(1 for o in period_orders if o.abandon_flag),
            "occupancy_by_area": occupancy_by_area,
            "charge_count_by_area": {int(k): v for k, v in metrics["charge_count_by_area"].items()},
            "wait_time_by_area": {int(k): v for k, v in metrics["wait_time_by_area"].items()},
            "central_delta": np.asarray(a_central["delta"]).tolist(),
            "central_q": np.asarray(a_central["q"]).tolist(),
            "central_p": np.asarray(a_central["p"]).tolist(),
            "area_actions": [np.asarray(a).tolist() for a in joint_action_list],
        }
        period_metrics_list.append(current_period_data)
        for car in Cars:
            if car.state == 0 and period[0] <= car.timeline < period[1]:
                car.timeline = period[1]

        next_period = [period[0] + par_cd.period_length, period[1] + par_cd.period_length]
        next_global_obs = get_global_observation(Orders, Cars, next_period, new_task)
        a_central_next = central_agent.select_action(next_global_obs, eval_mode=deterministic)
        next_obs = get_observation(
            new_task,
            Orders,
            Cars,
            next_period,
            period_index + 1,
            a_central_next,
        ) / 50.0
        next_adj = adj
        R_c = R_global - par_pearl.lambda_penalty * penalty
        processed_action_vec = np.concatenate([a_central['delta'], a_central['q'], a_central['p']])
        done_c = (period_index == len(par_cd.Periods) - 1)

        central_agent_transitions.append(
            (current_global_obs, processed_action_vec, np.array([R_c / central_ratio]), next_global_obs, np.array([done_c]))
        )

        done_a = (period_index == len(par_cd.Periods) - 1)
        for area_index, area in enumerate(par_cd.Areas):
            if accum_context:
                meta_learner_list[area_index].update_context(obs=obs.flatten(), action=joint_action_list[area_index], reward=np.array([R_list[area_index] / area_ratio]))
            _cur_obs[area_index].append(obs)
            _actions[area_index].append(joint_action_list[area_index])
            _rewards[area_index].append(R_list[area_index] / area_ratio)
            _order_rewards[area_index].append(R_components_list['order'][area_index] / area_ratio)
            _relocation_costs[area_index].append(R_components_list['relocation'][area_index] / area_ratio)
            _charge_costs[area_index].append(R_components_list['charge'][area_index] / area_ratio)
            _wait_costs[area_index].append(R_components_list['wait'][area_index] / area_ratio)
            _abandon_costs[area_index].append(R_components_list['abandon'][area_index] / area_ratio)
            _next_obs[area_index].append(next_obs)
            _dones[area_index].append(done_a)
            _adj[area_index].append(adj)
            _next_adj[area_index].append(next_adj)

    area_agent_trajs = dict(
        cur_obs=np.array(_cur_obs),
        actions=np.array(_actions),
        rewards=np.array(_rewards),
        order_rewards=np.array(_order_rewards),
        relocation_costs=np.array(_relocation_costs),
        charge_costs=np.array(_charge_costs),
        wait_costs=np.array(_wait_costs),
        abandon_costs=np.array(_abandon_costs),
        next_obs=np.array(_next_obs),
        dones=np.array(_dones),
        infos=np.array(_infos),
        adj=np.array(_adj),
        next_adj=np.array(_next_adj),
    )

    return area_agent_trajs, central_agent_transitions, period_metrics_list


def obtain_samples(iteration, task_index, max_iters, update_posterior, accum_context, meta_learner_list, central_agent, scene_seed=None, orders_file_id=None, deterministic=False, resample_z=True):
    all_area_trajs = []
    all_central_transitions = []
    all_period_metrics_list = []
    cur_iters = 0

    while cur_iters < max_iters:
        area_trajs_dict, central_transitions_list, period_metrics_list = rollout(
            iteration=iteration, cur_iters=cur_iters, task_index=task_index,
            accum_context=accum_context, meta_learner_list=meta_learner_list,
            central_agent=central_agent,
            scene_seed=None if scene_seed is None else int(scene_seed) * 1_000_003 + cur_iters,
            orders_file_id=orders_file_id,
            deterministic=deterministic,
        )
        all_area_trajs.append(area_trajs_dict)
        all_central_transitions.extend(central_transitions_list)
        all_period_metrics_list.extend(period_metrics_list)
        cur_iters += 1
        if resample_z:
            for meta_learner in meta_learner_list:
                meta_learner.agent.encoder.sample_z()

        if update_posterior:
            break

    return all_area_trajs, all_central_transitions, cur_iters, all_period_metrics_list


def collect_and_store_data(
    iteration,
    task_index,
    max_iters,
    meta_learner_list,
    central_agent,
    central_buffer,
    deterministic=False,
    resample_z=True,
    orders_file_id=None,
):
    for meta_learner in meta_learner_list:
        meta_learner.agent.policy.is_deterministic = deterministic

    area_trajs, central_transitions, num_collected_iters, all_period_metrics_list = obtain_samples(
        iteration=iteration,
        task_index=task_index,
        max_iters=max_iters,
        update_posterior=False,
        accum_context=False,
        meta_learner_list=meta_learner_list,
        central_agent=central_agent,
        scene_seed=iteration * 10000 + task_index,
        orders_file_id=orders_file_id,
        deterministic=deterministic,
        resample_z=resample_z,
    )

    for transition in central_transitions:
        s, a, r, s_next, d = transition
        central_buffer.add_sample(task=-1, obs=s, action=a, reward=r, next_obs=s_next, done=d)

    rl_buf = meta_learner_list[0].rl_replay_buffer
    if isinstance(rl_buf, MultiTaskSharedGraphReplayBuffer):
        rl_buf.add_trajs_all_areas(task_index, area_trajs)
    else:
        for area_index, meta_learner in enumerate(meta_learner_list):
            meta_learner.rl_replay_buffer.add_trajs_multiagent(task_index, area_trajs, area_index)

    enc_buf = meta_learner_list[0].encoder_replay_buffer
    if isinstance(enc_buf, SharedGraphEncoderStore):
        enc_buf.add_trajs(task_index, area_trajs)
    else:
        for area_index, meta_learner in enumerate(meta_learner_list):
            if meta_learner.encoder_replay_buffer is not None:
                meta_learner.encoder_replay_buffer.add_trajs_multiagent(task_index, area_trajs, area_index)

    return all_period_metrics_list


def collect_test_data(
    iteration, task_index, max_iters, update_posterior, meta_learner_list, central_agent,
    z_sample=True,
):
    with deterministic_eval_rng(par_pearl.seed * 100_003 + int(task_index)), \
            eval_modules([m.agent for m in meta_learner_list], [central_agent.policy]):
        for meta_learner in meta_learner_list:
            meta_learner.agent.encoder.clear_z(sample=z_sample)
            meta_learner.agent.policy.is_deterministic = True
        cur_trajs, all_period_metrics_list = _eval_trajs(
            iteration, task_index, max_iters, update_posterior,
            meta_learner_list, central_agent, z_sample,
        )
    return cur_trajs, all_period_metrics_list


def _eval_trajs(
    iteration, task_index, max_iters, update_posterior,
    meta_learner_list, central_agent, z_sample,
):
    cur_trajs = []
    cur_iter = 0
    while cur_iter < max_iters:
        area_trajs, central_transitions, num_iters, all_period_metrics_list = obtain_samples(
            iteration=iteration,
            task_index=task_index,
            max_iters=max_iters - cur_iter,
            update_posterior=update_posterior,
            accum_context=True,
            meta_learner_list=meta_learner_list,
            central_agent=central_agent,
            scene_seed=int(task_index),
            orders_file_id=par_pearl.eval_orders_file_id,
            resample_z=z_sample,
            deterministic=True,
        )
        cur_trajs.append(area_trajs)
        cur_iter += num_iters

        for meta_learner in meta_learner_list:
            meta_learner.agent.encoder.infer_posterior(
                meta_learner.agent.encoder.context, sample=z_sample
            )

    return cur_trajs, all_period_metrics_list


def meta_test(iteration, log_values_list, meta_learner_list, test_tasks, central_agent,
              n_eval_runs=N_EVAL_RUNS, tb_prefix="test", z_sample=True):
    return_metrics = []

    final_test_results_list = [{} for _ in range(par_cd.num_areas)]

    print(f"--- Starting Meta-Evaluation for {len(test_tasks)} tasks ({n_eval_runs} runs each) ---")
    for index in test_tasks:
        print(f"Evaluating task {index}...")

        task_returns_before_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_order_reward_before_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_relocation_cost_before_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_charge_cost_before_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_abandon_cost_before_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_wait_cost_before_per_agent = [[] for _ in range(par_cd.num_areas)]

        task_returns_after_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_order_reward_after_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_relocation_cost_after_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_charge_cost_after_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_abandon_cost_after_per_agent = [[] for _ in range(par_cd.num_areas)]
        task_wait_cost_after_per_agent = [[] for _ in range(par_cd.num_areas)]

        task_total_returns_before = []
        task_order_reward_before = []
        task_relocation_cost_before = []
        task_charge_cost_before = []
        task_abandon_cost_before = []
        task_wait_cost_before = []

        task_total_returns_after = []
        task_order_reward_after = []
        task_relocation_cost_after = []
        task_charge_cost_after = []
        task_abandon_cost_after = []
        task_wait_cost_after = []

        for _ in tqdm(range(n_eval_runs), desc=f"Task {index} Eval Runs"):
            trajs, all_period_metrics_list = collect_test_data(
                iteration=iteration,
                task_index=index,
                max_iters=par_pearl.max_iter * 2,
                update_posterior=True,
                meta_learner_list=meta_learner_list,
                central_agent=central_agent,
                z_sample=z_sample,
            )

            return_metrics.append(all_period_metrics_list)

            current_total_return_before = 0
            current_total_order_reward_before = 0
            current_total_relocation_cost_before = 0
            current_total_charge_cost_before = 0
            current_total_abandon_cost_before = 0
            current_total_wait_cost_before = 0

            current_total_return_after = 0
            current_total_order_reward_after = 0
            current_total_relocation_cost_after = 0
            current_total_charge_cost_after = 0
            current_total_abandon_cost_after = 0
            current_total_wait_cost_after = 0

            for area_index in range(par_cd.num_areas):
                return_before = np.sum(trajs[0][0]["rewards"][area_index])
                order_reward_before = np.sum(trajs[0][0]["order_rewards"][area_index])
                relocation_cost_before = np.sum(trajs[0][0]["relocation_costs"][area_index])
                charge_cost_before = np.sum(trajs[0][0]["charge_costs"][area_index])
                abandon_cost_before = np.sum(trajs[0][0]["abandon_costs"][area_index])
                wait_cost_before = np.sum(trajs[0][0]["wait_costs"][area_index])

                return_after = np.sum(trajs[1][0]["rewards"][area_index])
                order_reward_after = np.sum(trajs[1][0]["order_rewards"][area_index])
                relocation_cost_after = np.sum(trajs[1][0]["relocation_costs"][area_index])
                charge_cost_after = np.sum(trajs[1][0]["charge_costs"][area_index])
                abandon_cost_after = np.sum(trajs[1][0]["abandon_costs"][area_index])
                wait_cost_after = np.sum(trajs[1][0]["wait_costs"][area_index])

                task_returns_before_per_agent[area_index].append(return_before)
                task_order_reward_before_per_agent[area_index].append(order_reward_before)
                task_relocation_cost_before_per_agent[area_index].append(relocation_cost_before)
                task_charge_cost_before_per_agent[area_index].append(charge_cost_before)
                task_abandon_cost_before_per_agent[area_index].append(abandon_cost_before)
                task_wait_cost_before_per_agent[area_index].append(wait_cost_before)

                task_returns_after_per_agent[area_index].append(return_after)
                task_order_reward_after_per_agent[area_index].append(order_reward_after)
                task_relocation_cost_after_per_agent[area_index].append(relocation_cost_after)
                task_charge_cost_after_per_agent[area_index].append(charge_cost_after)
                task_abandon_cost_after_per_agent[area_index].append(abandon_cost_after)
                task_wait_cost_after_per_agent[area_index].append(wait_cost_after)

                current_total_return_before += return_before
                current_total_order_reward_before += order_reward_before
                current_total_relocation_cost_before += relocation_cost_before
                current_total_charge_cost_before += charge_cost_before
                current_total_abandon_cost_before += abandon_cost_before
                current_total_wait_cost_before += wait_cost_before

                current_total_return_after += return_after
                current_total_order_reward_after += order_reward_after
                current_total_relocation_cost_after += relocation_cost_after
                current_total_charge_cost_after += charge_cost_after
                current_total_abandon_cost_after += abandon_cost_after
                current_total_wait_cost_after += wait_cost_after

            task_total_returns_before.append(current_total_return_before)
            task_order_reward_before.append(current_total_order_reward_before)
            task_relocation_cost_before.append(current_total_relocation_cost_before)
            task_charge_cost_before.append(current_total_charge_cost_before)
            task_abandon_cost_before.append(current_total_abandon_cost_before)
            task_wait_cost_before.append(current_total_wait_cost_before)

            task_total_returns_after.append(current_total_return_after)
            task_order_reward_after.append(current_total_order_reward_after)
            task_relocation_cost_after.append(current_total_relocation_cost_after)
            task_charge_cost_after.append(current_total_charge_cost_after)
            task_abandon_cost_after.append(current_total_abandon_cost_after)
            task_wait_cost_after.append(current_total_wait_cost_after)

        for area_index in range(par_cd.num_areas):
            avg_return_before = np.mean(task_returns_before_per_agent[area_index])
            avg_order_reward_before = np.mean(task_order_reward_before_per_agent[area_index])
            avg_relocation_cost_before = np.mean(task_relocation_cost_before_per_agent[area_index])
            avg_charge_cost_before = np.mean(task_charge_cost_before_per_agent[area_index])
            avg_abandon_cost_before = np.mean(task_abandon_cost_before_per_agent[area_index])
            avg_wait_cost_before = np.mean(task_wait_cost_before_per_agent[area_index])

            avg_return_after = np.mean(task_returns_after_per_agent[area_index])
            avg_order_reward_after = np.mean(task_order_reward_after_per_agent[area_index])
            avg_relocation_cost_after = np.mean(task_relocation_cost_after_per_agent[area_index])
            avg_charge_cost_after = np.mean(task_charge_cost_after_per_agent[area_index])
            avg_abandon_cost_after = np.mean(task_abandon_cost_after_per_agent[area_index])
            avg_wait_cost_after = np.mean(task_wait_cost_after_per_agent[area_index])

            final_test_results_list[area_index][f"return_before_infer_task_{index}_area_{area_index}"] = avg_return_before
            final_test_results_list[area_index][f"order_reward_before_infer_task_{index}_area_{area_index}"] = avg_order_reward_before
            final_test_results_list[area_index][f"relocation_cost_before_infer_task_{index}_area_{area_index}"] = avg_relocation_cost_before
            final_test_results_list[area_index][f"charge_cost_before_infer_task_{index}_area_{area_index}"] = avg_charge_cost_before
            final_test_results_list[area_index][f"abandon_cost_before_infer_task_{index}_area_{area_index}"] = avg_abandon_cost_before
            final_test_results_list[area_index][f"wait_cost_before_infer_task_{index}_area_{area_index}"] = avg_wait_cost_before

            final_test_results_list[area_index][f"return_after_infer_task_{index}_area_{area_index}"] = avg_return_after
            final_test_results_list[area_index][f"order_reward_after_infer_task_{index}_area_{area_index}"] = avg_order_reward_after
            final_test_results_list[area_index][f"relocation_cost_after_infer_task_{index}_area_{area_index}"] = avg_relocation_cost_after
            final_test_results_list[area_index][f"charge_cost_after_infer_task_{index}_area_{area_index}"] = avg_charge_cost_after
            final_test_results_list[area_index][f"abandon_cost_after_infer_task_{index}_area_{area_index}"] = avg_abandon_cost_after
            final_test_results_list[area_index][f"wait_cost_after_infer_task_{index}_area_{area_index}"] = avg_wait_cost_after

        avg_total_before = np.mean(task_total_returns_before)
        avg_order_reward_before = np.mean(task_order_reward_before)
        avg_relocation_cost_before = np.mean(task_relocation_cost_before)
        avg_charge_cost_before = np.mean(task_charge_cost_before)
        avg_abandon_cost_before = np.mean(task_abandon_cost_before)
        avg_wait_cost_before = np.mean(task_wait_cost_before)

        avg_total_after = np.mean(task_total_returns_after)
        avg_order_reward_after = np.mean(task_order_reward_after)
        avg_relocation_cost_after = np.mean(task_relocation_cost_after)
        avg_charge_cost_after = np.mean(task_charge_cost_after)
        avg_abandon_cost_after = np.mean(task_abandon_cost_after)
        avg_wait_cost_after = np.mean(task_wait_cost_after)

        for area_index in range(par_cd.num_areas):
            final_test_results_list[area_index][f"total_return_before_infer_task_{index}"] = avg_total_before
            final_test_results_list[area_index][f"total_order_reward_before_infer_task_{index}"] = avg_order_reward_before
            final_test_results_list[area_index][f"total_relocation_cost_before_infer_task_{index}"] = avg_relocation_cost_before
            final_test_results_list[area_index][f"total_charge_cost_before_infer_task_{index}"] = avg_charge_cost_before
            final_test_results_list[area_index][f"total_abandon_cost_before_infer_task_{index}"] = avg_abandon_cost_before
            final_test_results_list[area_index][f"total_wait_cost_before_infer_task_{index}"] = avg_wait_cost_before

            final_test_results_list[area_index][f"total_return_after_infer_task_{index}"] = avg_total_after
            final_test_results_list[area_index][f"total_order_reward_after_infer_task_{index}"] = avg_order_reward_after
            final_test_results_list[area_index][f"total_relocation_cost_after_infer_task_{index}"] = avg_relocation_cost_after
            final_test_results_list[area_index][f"total_charge_cost_after_infer_task_{index}"] = avg_charge_cost_after
            final_test_results_list[area_index][f"total_abandon_cost_after_infer_task_{index}"] = avg_abandon_cost_after
            final_test_results_list[area_index][f"total_wait_cost_after_infer_task_{index}"] = avg_wait_cost_after

    for area_index in range(par_cd.num_areas):
        if log_values_list and log_values_list[area_index]:
            final_test_results_list[area_index][f"policy_loss_area_{area_index}"] = log_values_list[area_index]["policy_loss"]
            final_test_results_list[area_index][f"qf1_loss_area_{area_index}"] = log_values_list[area_index]["qf1_loss"]
            final_test_results_list[area_index][f"qf2_loss_area_{area_index}"] = log_values_list[area_index]["qf2_loss"]
            final_test_results_list[area_index][f"encoder_loss_area_{area_index}"] = log_values_list[area_index]["encoder_loss"]
            final_test_results_list[area_index][f"alpha_loss_area_{area_index}"] = log_values_list[area_index]["alpha_loss"]
            final_test_results_list[area_index][f"alpha_area_{area_index}"] = log_values_list[area_index]["alpha"]
            final_test_results_list[area_index][f"policy_entropy_area_{area_index}"] = log_values_list[area_index].get("policy_entropy", float("nan"))
            final_test_results_list[area_index][f"q_term_area_{area_index}"] = log_values_list[area_index].get("q_term", float("nan"))
            final_test_results_list[area_index][f"entropy_term_area_{area_index}"] = log_values_list[area_index].get("entropy_term", float("nan"))
            final_test_results_list[area_index][f"z_mean_area_{area_index}"] = log_values_list[area_index]["z_mean"]
            final_test_results_list[area_index][f"z_var_area_{area_index}"] = log_values_list[area_index]["z_var"]
            final_test_results_list[area_index][f"target_entropy_area_{area_index}"] = log_values_list[area_index]["target_entropy"]

        else:
            final_test_results_list[area_index][f"policy_loss_area_{area_index}"] = 0
            final_test_results_list[area_index][f"qf1_loss_area_{area_index}"] = 0
            final_test_results_list[area_index][f"qf2_loss_area_{area_index}"] = 0
            final_test_results_list[area_index][f"encoder_loss_area_{area_index}"] = 0
            final_test_results_list[area_index][f"alpha_loss_area_{area_index}"] = 0
            final_test_results_list[area_index][f"alpha_area_{area_index}"] = 0
            final_test_results_list[area_index][f"z_mean_area_{area_index}"] = 0
            final_test_results_list[area_index][f"z_var_area_{area_index}"] = 0
            final_test_results_list[area_index][f"target_entropy_area_{area_index}"] = 0

        meta_learner_list[area_index].visualize_within_tensorboard(
            final_test_results_list[area_index], iteration, area_index,
            tb_prefix=tb_prefix, eval_tasks=test_tasks,
        )

    score_keys = [
        key for key in final_test_results_list[0]
        if key.startswith("total_return_after_infer_task_")
    ]
    eval_score = (
        float(np.mean([final_test_results_list[0][k] for k in score_keys]))
        if score_keys else float("-inf")
    )
    return return_metrics, eval_score


def main():
    set_global_seed(par_pearl.seed)

    for _pp in (par_pearl, sac_par_pearl):
        _pp.alpha_init = AREA_ALPHA_INIT
        _pp.alpha_lr = AREA_ALPHA_LR
    agent_list = [SAC(
        observ_dim=par_pearl.observ_dim_multiagent,
        action_dim=6 * par_cd.num_areas,
        latent_dim=par_pearl.latent_dim,
        hidden_dim=582,
        encoder_input_dim=par_pearl.encoder_input_dim,
        encoder_output_dim=par_pearl.encoder_output_dim,
        device=device,
    ) for _ in range(par_cd.num_areas)]

    if not par_pearl.save_file_name:
        par_pearl.save_file_name = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_result_dir = result_dir_for(par_pearl.save_exp_name, par_pearl.save_file_name)

    print("Sampling fixed test tasks and initial train tasks...")
    current_train_tasks, fixed_eval_tasks, fixed_test_tasks_csv = sample_train_test_tasks(
        K_TRAIN=10, par_cd=par_cd, iteration=-1, save_dir=run_result_dir, seed=par_pearl.seed
    )
    initial_train_tasks = current_train_tasks
    if TEST_TASK_OVERRIDE is not None:
        fixed_test_tasks = list(TEST_TASK_OVERRIDE)
        print(f"[train_meta] test 任务已覆盖为自定义布局: {fixed_test_tasks}")
        if TEST_LAYOUT_META is not None:
            for item in TEST_LAYOUT_META:
                print(f"  {item}")
    else:
        fixed_test_tasks = fixed_test_tasks_csv
    print(f"Initial Train Tasks: {initial_train_tasks}\nFixed Eval Tasks: {fixed_eval_tasks}\nFixed Test Tasks: {fixed_test_tasks}")

    action_dim_area = 6 * par_cd.num_areas
    shared_rl_buffer = MultiTaskSharedGraphReplayBuffer(
        n_areas=par_cd.num_areas,
        obs_h=par_cd.num_areas,
        obs_w=par_pearl.observ_dim_multiagent,
        action_dim=action_dim_area,
        tasks=initial_train_tasks,
        max_size=par_pearl.max_buffer_size,
        initial_capacity=par_pearl.buffer_initial_capacity,
    )
    shared_encoder_store = SharedGraphEncoderStore(
        n_areas=par_cd.num_areas,
        obs_h=par_cd.num_areas,
        obs_w=par_pearl.observ_dim_multiagent,
        action_dim=action_dim_area,
        max_size=par_pearl.encoder_buffer_max_size,
        initial_capacity=par_pearl.buffer_initial_capacity,
    )

    meta_learner_list = [MetaLearner(
        agent=agent_list[i],
        observ_dim=par_pearl.observ_dim_multiagent,
        obs_h=par_cd.num_areas,
        obs_w=par_pearl.observ_dim_multiagent,
        action_dim=action_dim_area,
        train_tasks=initial_train_tasks,
        test_tasks=fixed_test_tasks,
        save_exp_name=par_pearl.save_exp_name,
        save_file_name=par_pearl.save_file_name,
        load_exp_name=par_pearl.load_exp_name,
        load_file_name=par_pearl.load_file_name,
        load_ckpt_num=par_pearl.load_ckpt_num,
        device=device,
        area_index=i,
        shared_rl_buffer=shared_rl_buffer,
        shared_encoder_store=shared_encoder_store,
    ) for i in range(par_cd.num_areas)]

    print("Initializing Central Agent...")
    dummy_task = par_cd.tasks[initial_train_tasks[0]]
    dummy_orders, dummy_cars = [], []
    obs_dim_c = get_global_observation(dummy_orders, dummy_cars, [0, 15], dummy_task).shape[0]
    action_dim_c = 3 * par_cd.num_areas

    central_agent = CentralAgent(
        num_areas=par_cd.num_areas,
        obs_dim=obs_dim_c,
        device=device,
        travel_time_matrix=np.array(par_cd.TravelTimeMat),
        alpha_init=CENTRAL_ALPHA_INIT,
        alpha_lr=CENTRAL_ALPHA_LR,
    )
    central_buffer = MultiTaskReplayBuffer(
        obs_h=1,
        obs_w=obs_dim_c,
        action_dim=action_dim_c,
        tasks=[-1],
        max_size=par_pearl.max_buffer_size,
        buffer_use_gat=False,
        initial_capacity=par_pearl.buffer_initial_capacity,
    )

    if par_pearl.load_exp_name and par_pearl.load_file_name:
        _central_load_path = central_ckpt_path(
            os.path.join(
                result_dir_for(par_pearl.load_exp_name, par_pearl.load_file_name),
                "model_params",
            ),
            par_pearl.load_ckpt_num,
        )
        if not central_agent.load_model(_central_load_path):
            raise FileNotFoundError(
                f"[续训] Central Agent ckpt 缺失: {_central_load_path}；"
                f"area agent 已按 load_exp_name/load_file_name 加载，"
                f"此处静默跳过会让上下两层训练进度不一致"
            )
    batch_size_c = 32
    set_global_seed(par_pearl.seed)

    INNER_LOOP_STEPS = 5
    PEARL_LOSS_WEIGHT = 1.0

    EVAL_EVERY = 5
    TEST_EVERY = 100
    LIGHT_EVAL_RUNS = 1
    FULL_EVAL_RUNS = 1
    SAVE_EVERY = 200
    best_eval_score = float("-inf")

    detailed_csv_path_task_list = _init_period_metrics_csv(
        meta_learner_list[0].result_path, fixed_test_tasks
    )
    eval_detailed_csv_path_task_list = _init_period_metrics_csv(
        meta_learner_list[0].result_path, fixed_eval_tasks, prefix="eval_"
    )

    _train_config_path = os.path.join(meta_learner_list[0].result_path, "train_config.json")
    _train_config = {
        "area_reward_rescale": bool(par_pearl.area_reward_rescale),
        "area_reward_scale": float(area_reward_scale),
        "area_ratio": float(area_ratio),
        "reward_norm_ratio": float(par_pearl.reward_norm_ratio),
        "num_areas": int(par_cd.num_areas),
        "gamma": float(par_pearl.gamma),
        "target_entropy_scale": float(par_pearl.target_entropy_scale),
        "alpha_init": float(AREA_ALPHA_INIT),
        "alpha_lr": float(AREA_ALPHA_LR),
        "central_alpha_init": float(CENTRAL_ALPHA_INIT),
        "central_alpha_lr": float(CENTRAL_ALPHA_LR),
        "central_target_entropy": float(central_agent.target_entropy),
        "area_target_entropy": float(meta_learner_list[0].agent.target_entropy),
        "area_log_sig_min": float(par_pearl.area_log_sig_min),
        "area_log_sig_max": float(par_pearl.area_log_sig_max),
        "num_iterations": int(par_pearl.num_iterations),
        "eval_every": int(EVAL_EVERY),
        "test_every": int(TEST_EVERY),
        "save_every": int(SAVE_EVERY),
        "light_eval_runs": int(LIGHT_EVAL_RUNS),
        "full_eval_runs": int(FULL_EVAL_RUNS),
        "price_affects_revenue": bool(par_cd.price_affects_revenue),
        "orders_scenario": ORDERS_SCENARIO,
        "cars_csv": CARS_CSV,
        "no_save_weights": bool(NO_SAVE_WEIGHTS),
    }
    if TEST_TASK_OVERRIDE is not None:
        _train_config["test_task_override"] = list(TEST_TASK_OVERRIDE)
    if TEST_LAYOUT_META is not None:
        _train_config["test_layouts"] = TEST_LAYOUT_META
    with open(_train_config_path, "w") as f:
        json.dump(_train_config, f, indent=2)
    print(f"[train_meta] 已落盘训练配置: {_train_config_path} -> {_train_config}")


    for iteration in range(par_pearl.start_iteration, par_pearl.num_iterations):

        current_train_tasks, _, _ = sample_train_test_tasks(K_TRAIN=10, par_cd=par_cd, iteration=iteration, save_dir=run_result_dir, seed=par_pearl.seed)
        for ml in meta_learner_list:
            ml.update_tasks(current_train_tasks)

        print(f"\n--- Iteration {iteration}: Data Collection for tasks: {current_train_tasks} ---")

        for index in tqdm(current_train_tasks, desc=f"Iter {iteration} Data Collection"):
            for meta_learner in meta_learner_list:
                if meta_learner.encoder_replay_buffer.task_buffers[index]._size > 0:
                    context_for_acting = meta_learner.sample_context(np.array([index]))
                    meta_learner.agent.encoder.infer_posterior(context_for_acting)
                else:
                    print(f"Buffer for task {index} is empty. Using prior z for initial rollout.")
                    meta_learner.agent.encoder.clear_z()

            collect_and_store_data(
                iteration=iteration,
                task_index=index,
                max_iters=par_pearl.num_sample_tasks,
                meta_learner_list=meta_learner_list,
                central_agent=central_agent,
                central_buffer=central_buffer
            )

        print(f"Start Central Agent updates...")
        if len(central_buffer.task_buffers[-1]) > batch_size_c:
            central_agent_logs = {}
            num_central_updates = par_pearl.num_meta_grads
            for _ in range(num_central_updates):
                batch = central_buffer.sample_batch(task=-1, batch_size=batch_size_c)
                log_values_c = central_agent.update_parameters(batch)

                if not central_agent_logs:
                    for key in log_values_c:
                        central_agent_logs[key] = []
                for key, value in log_values_c.items():
                    central_agent_logs[key].append(value)

            writer_c = meta_learner_list[0].writer
            if central_agent_logs:
                for key, values in central_agent_logs.items():
                    avg_value = np.mean(values)
                    writer_c.add_scalar(f"train_central_agent/{key}", avg_value, iteration)


        print(f"Start Bilevel meta-gradient updates for Area Agents...")
        iteration_logs = [{} for _ in range(par_cd.num_areas)]

        for i in range(par_pearl.num_meta_grads):
            for area_index, meta_learner in enumerate(meta_learner_list):

                indices = np.random.choice(meta_learner.train_tasks, meta_learner.meta_batch_size)
                support_context = meta_learner.sample_context(indices)
                support_transitions = meta_learner.sample_transition(indices)
                query_context = meta_learner.sample_context(indices)
                query_transitions = meta_learner.sample_transition(indices)

                log_values = meta_learner.agent.bilevel_train_model(
                    iteration=iteration,
                    meta_batch_size=meta_learner.meta_batch_size,
                    batch_size=meta_learner.batch_size,
                    support_context=support_context,
                    support_transitions=support_transitions,
                    query_context=query_context,
                    query_transitions=query_transitions,
                    pearl_loss_weight=PEARL_LOSS_WEIGHT,
                    inner_loop_steps=INNER_LOOP_STEPS
                )

                if not iteration_logs[area_index]:
                    for key in log_values:
                        iteration_logs[area_index][key] = []
                for key, value in log_values.items():
                    iteration_logs[area_index][key].append(value)

        averaged_logs_list = []
        for area_logs in iteration_logs:
            averaged_log_values = {}
            if area_logs:
                for key, values in area_logs.items():
                    averaged_log_values[key] = np.mean(values)
            averaged_logs_list.append(averaged_log_values)

        is_last = iteration == par_pearl.num_iterations - 1
        is_save_point = ((iteration + 1) % SAVE_EVERY == 0) or is_last
        is_periodic_eval = (iteration % EVAL_EVERY == 0)
        is_test_eval = (iteration % TEST_EVERY == 0) or is_last

        iter_eval_score = float("-inf")
        if is_periodic_eval:
            eval_period_metrics_list, iter_eval_score = meta_test(
                iteration, averaged_logs_list, meta_learner_list, fixed_eval_tasks,
                central_agent, n_eval_runs=LIGHT_EVAL_RUNS, tb_prefix="eval",
            )
            _append_period_metrics_csv(
                eval_detailed_csv_path_task_list, eval_period_metrics_list, LIGHT_EVAL_RUNS
            )

        if is_test_eval:
            all_period_metrics_list, _ = meta_test(
                iteration, averaged_logs_list, meta_learner_list, fixed_test_tasks,
                central_agent, n_eval_runs=FULL_EVAL_RUNS, tb_prefix="test",
            )
            _append_period_metrics_csv(
                detailed_csv_path_task_list, all_period_metrics_list, FULL_EVAL_RUNS
            )

        best_eval_score, is_best_save = update_best_eval_score(iter_eval_score, best_eval_score)
        if NO_SAVE_WEIGHTS:
            is_save_point = False
            is_best_save = False

        for tag, include_optimizers in decide_ckpt_writes(iteration, is_save_point, is_best_save):
            kind = "full ckpt" if include_optimizers else "best"
            print(
                f"--- Saving models at iteration {iteration} "
                f"(tag={tag}, {kind}, eval_score={iter_eval_score:.4f}, "
                f"best={best_eval_score:.4f}) ---"
            )
            for area_index, meta_learner in enumerate(meta_learner_list):
                meta_learner.save_model(
                    iteration=tag, area_index=area_index, include_optimizers=include_optimizers
                )
            central_agent_save_dir = os.path.join(meta_learner_list[0].result_path, "model_params")
            central_agent.save_model(
                iteration=tag, save_dir=central_agent_save_dir, include_optimizers=include_optimizers
            )

        _buffers = {id(meta_learner_list[0].rl_replay_buffer): meta_learner_list[0].rl_replay_buffer}
        for ml in meta_learner_list:
            _buffers[id(ml.encoder_replay_buffer)] = ml.encoder_replay_buffer
        for _buf in _buffers.values():
            evict_lru_task_buffers(_buf, par_pearl.max_task_buffers)

        import gc, ctypes
        torch.cuda.empty_cache()
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


if __name__ == '__main__':
    main()

