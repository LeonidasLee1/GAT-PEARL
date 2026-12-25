from Parameters import Parameters_PEARL, Parameters_CD
import numpy as np
import csv
import copy
from pathlib import Path
from datetime import datetime
import math
from utils import (
    cal_charging_SOC,
    AVG_FARE_FROM,
    AVG_COST_FROM,
    AVG_SOC_FROM,
    AVG_TIME_FROM,
)
from Class.Car import Car
from Class.Order import Order
from Class.Set import Charging_Need
from typing import List
import time
from collections import defaultdict, deque
from Loaddata import LoadData

par_cd = Parameters_CD()
par_pearl = Parameters_PEARL()

loader = LoadData()
TravelDisMat, TravelSocCostMat, TravelTimeMat, TravelFareMat, TravelCostMat = loader.build_travel_matrices(
    area_order=par_cd.Areas,
)
par_cd.TravelDisMat = TravelDisMat
par_cd.TravelSocCostMat = TravelSocCostMat
par_cd.TravelTimeMat = TravelTimeMat
par_cd.TravelFareMat = TravelFareMat
par_cd.TravelCostMat = TravelCostMat


_AREA_TO_IDX = {area: idx for idx, area in enumerate(par_cd.Areas)}
_STATE_TO_IDX = {state: idx for idx, state in enumerate(par_cd.car_state_list)}

_ADJ_STATIC = None

def get_adj(task):
    global _ADJ_STATIC
    if _ADJ_STATIC is None:
        n = par_cd.num_areas
        adj = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                adj[i][j] = (
                    1 if i == j
                    else 1 / TravelDisMat[i][j]
                )
        _ADJ_STATIC = np.expand_dims(adj, axis=0)
    return _ADJ_STATIC.copy()


def get_global_observation(Orders, Cars, period, new_task):
    n_areas = par_cd.num_areas
    p0 = period[0]
    p1 = period[1]
    demand_end = p1 + 3 * par_cd.period_length
    wait_cnt = [0] * n_areas
    demand_pred = [0] * n_areas
    idle_cnt = [0] * n_areas
    soc_vals = [[] for _ in range(n_areas)]

    for o in Orders:
        if o.pickup_flag != 0 or o.abandon_flag != 0:
            continue
        if o.pickup not in _AREA_TO_IDX:
            continue
        idx = _AREA_TO_IDX[o.pickup]
        t = o.pickup_time_waiting
        if p0 <= t < p1:
            wait_cnt[idx] += 1
        elif p1 <= t < demand_end:
            demand_pred[idx] += 1

    for c in Cars:
        if c.location not in _AREA_TO_IDX:
            continue
        if not (p0 <= c.timeline < p1):
            continue
        idx = _AREA_TO_IDX[c.location]
        soc_vals[idx].append(c.battery_SOC)
        if c.state in [0, 5]:
            idle_cnt[idx] += 1

    feats = []
    soc_fallback = par_cd.SOC_max / 2
    for area_index in range(n_areas):
        charging_piles_num = new_task[area_index][1]
        occupied_charging_piles_num = new_task[area_index][2]
        charging_station_yes_or_no = int(charging_piles_num > 0)
        feats += [charging_station_yes_or_no * 50, charging_piles_num, occupied_charging_piles_num]
        feats.append(wait_cnt[area_index])
        feats.append(demand_pred[area_index])
        feats.append(idle_cnt[area_index])
        area_soc = soc_vals[area_index]
        feats.append(np.mean(area_soc) if area_soc else soc_fallback)

    return np.asarray(feats)


def get_observation(task, Orders, Cars, period, period_index, central_action):
    delta, q, p = central_action['delta'], central_action['q'], central_action['p']
    n_areas = par_cd.num_areas
    area_to_idx = _AREA_TO_IDX
    soc_split = par_cd.SOC_max / par_cd.vehicle_type
    state_to_idx = _STATE_TO_IDX
    n_states = len(par_cd.car_state_list)

    order_pd = np.zeros((n_areas, n_areas), dtype=np.int32)
    for order in Orders:
        if order.pickup_flag != 0 or order.abandon_flag != 0:
            continue
        if not (period[0] <= order.pickup_time_waiting < period[1]):
            continue
        i = area_to_idx.get(order.pickup)
        j = area_to_idx.get(order.deliver)
        if i is not None and j is not None:
            order_pd[i, j] += 1

    low_state_counts = np.zeros((n_areas, n_states), dtype=np.int32)
    high_state_counts = np.zeros((n_areas, n_states), dtype=np.int32)
    incoming_counts = np.zeros((n_areas, par_cd.num_incoming_periods), dtype=np.int32)

    for car in Cars:
        area_idx = area_to_idx.get(car.location)
        if area_idx is None:
            continue

        if period[0] <= car.timeline < period[1]:
            s_idx = state_to_idx.get(car.state)
            if s_idx is not None:
                if car.battery_SOC <= soc_split:
                    low_state_counts[area_idx, s_idx] += 1
                else:
                    high_state_counts[area_idx, s_idx] += 1

        if car.state == 2:
            t = car.timeline
            for i in range(par_cd.num_incoming_periods):
                left = period[0] + i * par_cd.period_length
                right = period[1] + i * par_cd.period_length
                if left <= t < right:
                    incoming_counts[area_idx, i] += 1

    node_features = []
    period_tail = [period_index] * par_pearl.state_period_num
    for area_index in range(n_areas):
        temp_feature = []

        charging_piles_num = task[area_index][1]
        occupied_charging_piles_num = task[area_index][2]
        charging_station_yes_or_no = int(charging_piles_num > 0)
        temp_feature += [charging_station_yes_or_no * 50, charging_piles_num, occupied_charging_piles_num]

        temp_feature.extend(order_pd[area_index, :].tolist())
        temp_feature.extend(order_pd[:, area_index].tolist())

        for s in range(n_states):
            temp_feature.append(int(low_state_counts[area_index, s]))
            temp_feature.append(int(high_state_counts[area_index, s]))

        temp_feature.extend(incoming_counts[area_index, :].tolist())
        temp_feature.extend(period_tail)
        temp_feature.extend([delta[area_index], q[area_index], p[area_index]])
        node_features.append(temp_feature)

    features = np.array(node_features)
    features = np.expand_dims(features, axis=0)
    return features


def PeriodSimulation_Heuristic(Orders: List[Order], Cars: List[Car], period, period_index, operation_action_list, charging_station_position, nearest_charging_SOC_Cost, nearest_charging_position, new_task, central_action):
    period_orders = [order for order in Orders if order.pickup_flag == 0 and order.abandon_flag == 0 and
                     period[0] <= order.pickup_time_waiting < period[1]]

    charging_needs = [Charging_Need(charging_area=a, charging_time=b)
                                  for a in charging_station_position for b in par_cd.charging_time]

    R = 0
    R_order = 0
    R_relocation = 0
    R_charge = 0
    R_wait = 0
    R_abandon = 0

    R_list = [0 for _ in range(par_cd.num_areas)]
    R_order_list = [0 for _ in range(par_cd.num_areas)]
    R_relocation_list = [0 for _ in range(par_cd.num_areas)]
    R_charge_list = [0 for _ in range(par_cd.num_areas)]
    R_wait_list = [0 for _ in range(par_cd.num_areas)]
    R_abandon_list = [0 for _ in range(par_cd.num_areas)]

    metric_total_wait_time = 0.0
    metric_charge_count = 0
    metric_order_count = 0
    metric_charge_count_by_area = defaultdict(int)
    metric_wait_time_by_area = defaultdict(float)

    metric_abandon_count = 0
    metric_forced_charge_count = 0
    metric_soc_delivered = 0.0
    metric_charge_minutes = 0.0
    metric_charge_area_energy = defaultdict(float)

    metric_reloc_attempts = 0
    metric_reloc_executed = 0
    metric_reloc_self_loop = 0
    metric_reloc_reach_failed = 0

    delta = central_action['delta']
    q = central_action['q']
    p = central_action['p']

    area_to_index_map = {area: i for i, area in enumerate(par_cd.Areas)}

    def order_profit(origin_idx, dest_idx, p_origin):
        return par_cd.TravelFareMat[origin_idx][dest_idx] * (1.0 + p_origin) - par_cd.TravelCostMat[origin_idx][dest_idx]

    def potential_charge_order_profit(serve_idx, p_serve, soc_gain, t_back):
        t_operate = par_cd.Periods[-1][1] - t_back
        if t_operate <= 0 or soc_gain <= 0:
            return 0.0
        n_by_soc = soc_gain / AVG_SOC_FROM[serve_idx]
        n_by_time = t_operate / AVG_TIME_FROM[serve_idx]
        n_trips = n_by_soc if n_by_soc < n_by_time else n_by_time
        return n_trips * (AVG_FARE_FROM[serve_idx] * (1.0 + p_serve) - AVG_COST_FROM[serve_idx])

    def has_soc_for(car, cost, reserve=0):
        return car.battery_SOC - cost - reserve >= par_cd.SOC_min

    def consume_soc(car, cost):
        after = car.battery_SOC - cost
        if after < par_cd.SOC_min - 1e-9:
            raise AssertionError(
                f"car {car.id} SOC={car.battery_SOC:.3f} - {cost} < {par_cd.SOC_min}"
            )
        car.battery_SOC = after

    def travel_cost(i, j):
        return par_cd.TravelCostMat[i][j]

    def charge_cost(charging_time):
        return par_cd.cc * charging_time

    def wait_minutes(window_start, window_end, appear_time):
        clipped_start = max(window_start, appear_time)
        return max(0.0, window_end - clipped_start)

    def add_order_reward(area_idx, dest_idx, p_origin):
        nonlocal R, R_order
        profit = order_profit(
            area_idx, dest_idx, p_origin if par_cd.price_affects_revenue else 0.0
        )
        R += profit
        R_list[area_idx] += profit
        R_order += profit
        R_order_list[area_idx] += profit
        return profit

    def add_charge_travel_cost(area_idx, to_idx):
        nonlocal R, R_charge
        cost = travel_cost(area_idx, to_idx)
        R -= cost
        R_list[area_idx] -= cost
        R_charge += cost
        R_charge_list[area_idx] += cost
        return cost

    def add_charge_energy_cost(area_idx, charging_time):
        nonlocal R, R_charge
        cost = charge_cost(charging_time)
        R -= cost
        R_list[area_idx] -= cost
        R_charge += cost
        R_charge_list[area_idx] += cost
        return cost

    def add_reloc_cost(car, area_idx, from_idx, to_idx, travel_start, travel_time):
        nonlocal R, R_relocation
        cost = travel_cost(from_idx, to_idx)
        if travel_time <= 0:
            R -= cost
            R_list[area_idx] -= cost
            R_relocation += cost
            R_relocation_list[area_idx] += cost
            return cost
        car.reloc_cost_pending = (
            travel_start, travel_start + travel_time, cost, area_idx
        )
        return cost

    def settle_reloc_cost(car):
        nonlocal R, R_relocation
        pending = car.reloc_cost_pending
        if pending is None:
            return 0.0
        cursor, end, remaining_cost, area_idx = pending
        seg_start = max(cursor, period[0])
        seg_end = min(end, period[1])
        if seg_end <= seg_start:
            return 0.0
        share = remaining_cost * (seg_end - seg_start) / (end - cursor)
        R -= share
        R_list[area_idx] -= share
        R_relocation += share
        R_relocation_list[area_idx] += share
        if seg_end >= end:
            car.reloc_cost_pending = None
        else:
            car.reloc_cost_pending = (seg_end, end, remaining_cost - share, area_idx)
        return share

    def add_wait_cost(area_idx, amount):
        nonlocal R, R_wait
        R -= amount
        R_list[area_idx] -= amount
        R_wait += amount
        R_wait_list[area_idx] += amount

    def add_abandon_cost(area_idx, amount):
        nonlocal R, R_abandon
        R -= amount
        R_list[area_idx] -= amount
        R_abandon += amount
        R_abandon_list[area_idx] += amount

    for car in Cars:
        settle_reloc_cost(car)

    for duration in par_cd.Durations[period_index * par_cd.period_length:(period_index + 1) * par_cd.period_length]:
        for car in Cars:
            if car.state in [1, 2] and duration[0] <= car.timeline < duration[1]:
                car.state = 0

        for car in Cars:
            if car.state == 4 and car.charging_start_time + car.charging_operation[1] <= duration[0]:
                new_task[area_to_index_map[car.location]][2] -= 1
                car.state = 0
                car.timeline = duration[0]
                car.charging_operation = None
                car.charging_start_soc = None
                car.charging_start_time = None
                car.charge_decision_area = None
                car.charge_forced = False

        duration_orders_by_area = {area: [] for area in par_cd.Areas}
        for order in period_orders:
            if order.abandon_flag == 0 and duration[0] <= order.pickup_time_waiting < duration[1]:
                duration_orders_by_area[order.pickup].append(order)

        duration_cars_low_by_area = {area: [] for area in par_cd.Areas}
        duration_cars_high_by_area = {area: [] for area in par_cd.Areas}
        cars_incoming_arrivals = defaultdict(list)
        cars_charging_until = defaultdict(list)
        cars_waiting_at = defaultdict(int)
        for car in Cars:
            if car.state == 3:
                cars_incoming_arrivals[car.location].append(car.timeline)
            elif car.state == 4:
                cars_charging_until[car.location].append(
                    car.charging_start_time + car.charging_operation[1]
                )
            elif car.state == 5:
                cars_waiting_at[car.location] += 1

            if car.state != 0:
                continue
            if not (duration[0] <= car.timeline < duration[1]):
                continue
            if car.battery_SOC <= par_cd.SOC_max / par_cd.vehicle_type:
                duration_cars_low_by_area[car.location].append(car)
            else:
                duration_cars_high_by_area[car.location].append(car)

        def cars_claiming_pile(station_area, t):
            n = cars_waiting_at[station_area]
            for fin in cars_charging_until[station_area]:
                if fin > t:
                    n += 1
            for arr in cars_incoming_arrivals[station_area]:
                if arr <= t:
                    n += 1
            return n

        def pile_limit_of(station_idx):
            return math.floor(new_task[station_idx][1] * q[station_idx])

        pile_limits = [pile_limit_of(i) for i in range(par_cd.num_areas)]

        def charge_option_score(car, charging_need, A_bias, wait_hat):
            tau = charging_need.charging_time
            soc_gain = cal_charging_SOC(car.battery_SOC, tau)
            station_idx = area_to_index_map[charging_need.charging_area]
            t_back = car.timeline + wait_hat + tau
            potential = potential_charge_order_profit(station_idx, p[station_idx], soc_gain, t_back)
            return (
                charging_need.base_score
                - par_cd.cc * tau
                - par_cd.cq * wait_hat
                + A_bias * soc_gain / tau
                + potential
            )

        def best_charge_option(car, alpha, quota):
            origin = quota['origin']
            dynamic = quota['dynamic']
            from_idx = area_to_index_map[car.location]
            best_need = None
            best_score = None
            for need in charging_needs:
                station_idx = area_to_index_map[need.charging_area]
                if dynamic[station_idx] >= origin[station_idx]:
                    continue
                if not has_soc_for(car, par_cd.TravelSocCostMat[from_idx][station_idx]):
                    continue
                travel_time = par_cd.TravelTimeMat[from_idx][station_idx]
                if cars_claiming_pile(need.charging_area, car.timeline + travel_time) >= pile_limits[station_idx]:
                    continue
                A_bias = alpha * max(0, (origin[station_idx] - dynamic[station_idx]) / D_remain)
                score = charge_option_score(car, need, A_bias, travel_time)
                if best_need is None or score > best_score:
                    best_need = need
                    best_score = score
            return best_need, best_score

        def send_to_charge(car, charging_need, forced=False):
            from_idx = area_to_index_map[car.location]
            to_idx = area_to_index_map[charging_need.charging_area]
            consume_soc(car, par_cd.TravelSocCostMat[from_idx][to_idx])
            car.timeline += par_cd.TravelTimeMat[from_idx][to_idx]
            car.state = 3
            car.location = charging_need.charging_area
            car.charging_operation = (charging_need.charging_area, charging_need.charging_time)
            car.charge_decision_area = from_idx
            car.charge_forced = forced
            cars_incoming_arrivals[charging_need.charging_area].append(car.timeline)
            add_charge_travel_cost(from_idx, to_idx)

        def open_charge_record(car, charging_area):
            car.charge_time_list.append((charging_area, 0))

        def accrue_wait_record(car, charging_area, wait_time):
            if car.charging_waiting_time == 0:
                car.wait_time_list.append((charging_area, 0))
            car.charging_waiting_time += wait_time
            car.wait_time_list[-1] = (charging_area, car.charging_waiting_time)

        def charged_minutes(car, t):
            return min(max(t - car.charging_start_time, 0.0), car.charging_operation[1])

        def can_plug(car, occupancy, pile_limit, total_piles):
            cap = total_piles if car.charge_forced else pile_limit
            return occupancy < cap

        for area_index, area in enumerate(par_cd.Areas):
            operation_action = operation_action_list[area_index]

            duration_orders = duration_orders_by_area[area]
            for order in duration_orders:
                dest_idx = area_to_index_map[order.deliver]
                order.base_score = (
                    order_profit(area_index, dest_idx, p[area_index])
                    + par_cd.cw * max(0.0, duration[0] - order.pickup_time)
                )
            for charging_need in charging_needs:
                charging_need.base_score = -travel_cost(
                    area_index, area_to_index_map[charging_need.charging_area]
                )

            D_remain = max(1, int((period[1] - duration[1]) / par_cd.duration_length))
            for order in duration_orders:
                molecule_high = operation_action.high_SOC_matching['origin'][area_to_index_map[order.deliver]] - \
                                operation_action.high_SOC_matching['dynamic'][area_to_index_map[order.deliver]]
                A_order_high = par_cd.alpha_order_high * max(0, molecule_high / D_remain)
                order.adjust_score_high_SOC = order.base_score + A_order_high

                molecule_low = operation_action.low_SOC_matching['origin'][area_to_index_map[order.deliver]] - \
                               operation_action.low_SOC_matching['dynamic'][area_to_index_map[order.deliver]]
                A_order_low = par_cd.alpha_order_low * max(0, molecule_low / D_remain)
                order.adjust_score_low_SOC = order.base_score + A_order_low

            duration_cars_low_SOC = list(duration_cars_low_by_area[area])
            for car in list(duration_cars_low_SOC):
                if car.battery_SOC > par_cd.SOC_min + nearest_charging_SOC_Cost[area_index]:
                    continue

                candidate_positions = nearest_charging_position[area_index]
                if not candidate_positions:
                    continue

                from_idx = area_to_index_map[car.location]
                best_charging_area = max(
                    candidate_positions,
                    key=lambda pos: new_task[area_to_index_map[pos]][1] - cars_claiming_pile(
                        pos, car.timeline + par_cd.TravelTimeMat[from_idx][area_to_index_map[pos]]
                    )
                )

                to_idx = area_to_index_map[best_charging_area]
                if not has_soc_for(car, par_cd.TravelSocCostMat[from_idx][to_idx]):
                    continue

                send_to_charge(car, Charging_Need(best_charging_area, par_cd.charging_time[-1]),
                               forced=True)
                operation_action.low_SOC_charging['dynamic'][to_idx] += 1
                duration_cars_low_SOC.remove(car)

            duration_cars_high_SOC = list(duration_cars_high_by_area[area])
            duration_cars_high_SOC.sort(key=lambda c: c.battery_SOC, reverse=True)
            duration_orders_sorted = sorted(
                [o for o in duration_orders if o.pickup_flag == 0 and duration[0] <= o.abandon_time],
                key=lambda order: order.adjust_score_high_SOC,
                reverse=True,
            )

            for order in duration_orders_sorted:
                deliver_idx = area_to_index_map[order.deliver]
                dyn = operation_action.high_SOC_matching['dynamic'][deliver_idx]
                org = operation_action.high_SOC_matching['origin'][deliver_idx]

                if dyn >= org:
                    continue

                trip_soc = par_cd.TravelSocCostMat[area_index][deliver_idx]
                soc_need = trip_soc + nearest_charging_SOC_Cost[deliver_idx] + par_cd.SOC_min
                if not duration_cars_high_SOC or duration_cars_high_SOC[0].battery_SOC < soc_need:
                    continue
                car = duration_cars_high_SOC[0]

                consume_soc(car, trip_soc)
                car.location = order.deliver
                car.order.append(order.id)
                car.state = 1
                car.timeline = max(car.timeline, order.pickup_time_waiting) + par_cd.TravelTimeMat[area_index][deliver_idx]

                order.pickup_flag = 1

                metric_order_count += 1

                add_order_reward(area_index, deliver_idx, p[area_index])

                operation_action.high_SOC_matching['dynamic'][deliver_idx] += 1

                duration_cars_high_SOC.remove(car)

            duration_cars_low_SOC.sort(key=lambda c: c.battery_SOC, reverse=True)
            orders_sorted_low = sorted(
                [o for o in duration_orders if o.pickup_flag == 0 and duration[0] <= o.abandon_time],
                key=lambda o: o.adjust_score_low_SOC,
                reverse=True
            )

            for order in orders_sorted_low:
                deliver_idx = area_to_index_map[order.deliver]
                dyn = operation_action.low_SOC_matching['dynamic'][deliver_idx]
                org = operation_action.low_SOC_matching['origin'][deliver_idx]
                if dyn >= org:
                    continue

                trip_soc = par_cd.TravelSocCostMat[area_index][deliver_idx]
                soc_need = trip_soc + nearest_charging_SOC_Cost[deliver_idx] + par_cd.SOC_min
                if not duration_cars_low_SOC or duration_cars_low_SOC[0].battery_SOC < soc_need:
                    continue
                car = duration_cars_low_SOC[0]

                consume_soc(car, trip_soc)
                car.location = order.deliver
                car.order.append(order.id)
                car.state = 1
                car.timeline = max(car.timeline, order.pickup_time_waiting) + par_cd.TravelTimeMat[area_index][deliver_idx]

                order.pickup_flag = 1

                metric_order_count += 1

                add_order_reward(area_index, deliver_idx, p[area_index])

                operation_action.low_SOC_matching['dynamic'][deliver_idx] += 1
                duration_cars_low_SOC.remove(car)

            duration_cars_low_SOC.sort(key=lambda c: c.battery_SOC)
            for car in duration_cars_low_SOC:
                best_charging_need, max_score = best_charge_option(
                    car, par_cd.alpha_charge_low, operation_action.low_SOC_charging
                )
                if best_charging_need is None or max_score < 0:
                    continue

                send_to_charge(car, best_charging_need)
                operation_action.low_SOC_charging['dynamic'][
                    area_to_index_map[best_charging_need.charging_area]
                ] += 1

            duration_cars_high_SOC.sort(key=lambda c: c.battery_SOC)
            for car in duration_cars_high_SOC:
                best_charging_need, max_score = best_charge_option(
                    car, par_cd.alpha_charge_high, operation_action.high_SOC_charging
                )
                if best_charging_need is None or max_score < 0:
                    continue

                send_to_charge(car, best_charging_need)
                operation_action.high_SOC_charging['dynamic'][
                    area_to_index_map[best_charging_need.charging_area]
                ] += 1

            for order in duration_orders:
                if order.pickup_flag == 1:
                    continue

                order.pickup_time_waiting = duration[1]

                if order.pickup_time_waiting >= order.abandon_time:
                    order.abandon_flag = 1
                    wait_cost = par_cd.cw * wait_minutes(duration[0], order.abandon_time, order.pickup_time)
                    add_wait_cost(area_index, wait_cost)
                    add_abandon_cost(area_index, par_cd.ca)
                    metric_abandon_count += 1
                else:
                    wait_cost = par_cd.cw * wait_minutes(duration[0], duration[1], order.pickup_time)
                    add_wait_cost(area_index, wait_cost)

        for charging_area in charging_station_position:
            charging_area_index = area_to_index_map[charging_area]
            total_piles = new_task[charging_area_index][1]
            available_pile_limit = math.floor(total_piles * q[charging_area_index])

            waiting_cars = [car for car in Cars if car.state == 5 and duration[0] <= car.timeline < duration[1] and car.location == charging_area]
            sorted_waiting_cars = sorted(waiting_cars, key=lambda car: (car.charging_waiting_time, car.battery_SOC * -1), reverse=True)

            for car in sorted_waiting_cars:
                if can_plug(car, new_task[charging_area_index][2], available_pile_limit, total_piles):
                    car.charging_start_soc = car.battery_SOC
                    car.charging_start_time = car.timeline
                    car.state = 4
                    new_task[charging_area_index][2] += 1

                    metric_charge_count += 1
                    metric_charge_count_by_area[charging_area] += 1
                    if car.charge_forced:
                        metric_forced_charge_count += 1

                    car.charging_waiting_time = 0

                    open_charge_record(car, charging_area)

                else:
                    wait_time = duration[1] - car.timeline

                    metric_total_wait_time += wait_time
                    metric_wait_time_by_area[charging_area] += wait_time

                    accrue_wait_record(car, charging_area, wait_time)

        for charging_area in charging_station_position:
            charging_area_index = area_to_index_map[charging_area]
            total_piles = new_task[charging_area_index][1]
            available_pile_limit = math.floor(total_piles * q[charging_area_index])

            pre_charging_cars = [car for car in Cars if car.state == 3 and duration[0] <= car.timeline < duration[1] and car.location == charging_area]
            sorted_pre_charging_cars = sorted(pre_charging_cars, key=lambda car: (car.charging_waiting_time, car.battery_SOC * -1), reverse=True)

            for car in sorted_pre_charging_cars:
                if can_plug(car, new_task[charging_area_index][2], available_pile_limit, total_piles):
                    car.charging_start_soc = car.battery_SOC
                    car.charging_start_time = car.timeline
                    car.state = 4
                    new_task[charging_area_index][2] += 1

                    metric_charge_count += 1
                    metric_charge_count_by_area[charging_area] += 1
                    if car.charge_forced:
                        metric_forced_charge_count += 1

                    open_charge_record(car, charging_area)

                else:
                    wait_time = duration[1] - car.timeline
                    car.state = 5

                    metric_total_wait_time += wait_time
                    metric_wait_time_by_area[charging_area] += wait_time

                    accrue_wait_record(car, charging_area, wait_time)

        for car in Cars:
            if car.state == 4:
                elapsed = charged_minutes(car, duration[1])
                prev_elapsed = charged_minutes(car, duration[0])
                soc_before_tail = car.battery_SOC
                car.battery_SOC = car.charging_start_soc + cal_charging_SOC(
                    car.charging_start_soc, elapsed
                )
                add_charge_energy_cost(
                    car.charge_decision_area,
                    elapsed - prev_elapsed,
                )
                car.charge_time_list[-1] = (car.location, elapsed)
                metric_soc_delivered += car.battery_SOC - soc_before_tail
                metric_charge_minutes += elapsed - prev_elapsed
                metric_charge_area_energy[car.location] += car.battery_SOC - soc_before_tail
            if car.state in (0, 4, 5) and duration[0] <= car.timeline < duration[1]:
                car.timeline = duration[1]

    def can_relocate(car, nearest_charging_SOC_Cost):
        loc_idx = area_to_index_map[car.location]

        min_soc_need = min(
            par_cd.TravelSocCostMat[loc_idx][j] + nearest_charging_SOC_Cost[j]
            for j in range(par_cd.num_areas)
        )
        return car.battery_SOC >= min_soc_need + par_cd.SOC_min

    def can_reach(car, to_idx, nearest_charging_SOC_Cost):
        from_idx = area_to_index_map[car.location]
        soc_need = (
            par_cd.TravelSocCostMat[from_idx][to_idx] +
            nearest_charging_SOC_Cost[to_idx]
        )
        return car.battery_SOC >= soc_need + par_cd.SOC_min

    def execute_relocation_for_group(
            area_index,
            area_cars: deque,
            biased_demand: np.ndarray,
            actual_net_flow: np.ndarray,
            nearest_charging_SOC_Cost):
        total_demand = float(np.sum(biased_demand))
        total_cars = len(area_cars)

        if total_cars == 0 or total_demand <= 0:
            return

        target_order = sorted(
            range(par_cd.num_areas),
            key=lambda j: nearest_charging_SOC_Cost[j],
            reverse=True,
        )

        def relocate_one_car_to(relocation_area_index: int):
            nonlocal area_cars, actual_net_flow, metric_reloc_attempts
            nonlocal metric_reloc_self_loop, metric_reloc_reach_failed, metric_reloc_executed

            if not area_cars:
                return
            metric_reloc_attempts += 1

            car = area_cars.pop()

            relocation_area = par_cd.Areas[relocation_area_index]
            to_idx = relocation_area_index

            if car.location == relocation_area:
                metric_reloc_self_loop += 1
                car.timeline = max(car.timeline, period[1])
                return

            if not can_reach(car, to_idx, nearest_charging_SOC_Cost):
                metric_reloc_reach_failed += 1
                car.timeline = max(car.timeline, period[1])
                return

            from_idx = area_to_index_map[car.location]

            travel_time = par_cd.TravelTimeMat[from_idx][to_idx]
            travel_start = car.timeline
            consume_soc(car, par_cd.TravelSocCostMat[from_idx][to_idx])
            car.timeline += travel_time
            car.state = 2
            car.location = relocation_area
            metric_reloc_executed += 1

            actual_net_flow[area_index] -= 1
            actual_net_flow[to_idx] += 1

            add_reloc_cost(car, area_index, from_idx, to_idx, travel_start, travel_time)

        if total_cars >= total_demand:
            for relocation_area_index in target_order:
                num_to_relocate = int(biased_demand[relocation_area_index])
                for _ in range(num_to_relocate):
                    relocate_one_car_to(relocation_area_index)

        else:
            raw_ratios = biased_demand
            ratio_sum = float(np.sum(raw_ratios))
            if ratio_sum <= 0:
                return

            normalized_ratios = [x / ratio_sum for x in raw_ratios]
            base_alloc = [math.floor(total_cars * r) for r in normalized_ratios]
            allocated = sum(base_alloc)
            remaining = total_cars - allocated

            fractional_parts = [
                (total_cars * r - math.floor(total_cars * r), idx)
                for idx, r in enumerate(normalized_ratios)
            ]
            fractional_parts.sort(reverse=True)
            for k in range(remaining):
                idx = fractional_parts[k][1]
                base_alloc[idx] += 1

            for relocation_area_index in target_order:
                num_to_relocate = base_alloc[relocation_area_index]
                for _ in range(num_to_relocate):
                    relocate_one_car_to(relocation_area_index)

    period_cars_left_low_SOC = [
        car for car in Cars
        if car.state == 0
        and period[0] <= car.timeline <= period[1]
        and car.battery_SOC <= par_cd.SOC_max / par_cd.vehicle_type
        and can_relocate(car, nearest_charging_SOC_Cost)
    ]

    period_cars_left_high_SOC = [
        car for car in Cars
        if car.state == 0
        and period[0] <= car.timeline <= period[1]
        and car.battery_SOC > par_cd.SOC_max / par_cd.vehicle_type
        and can_relocate(car, nearest_charging_SOC_Cost)
    ]

    actual_net_flow = np.zeros(par_cd.num_areas)

    high_buckets = defaultdict(deque)
    low_buckets = defaultdict(deque)
    for car in period_cars_left_high_SOC:
        high_buckets[car.location].append(car)
    for car in period_cars_left_low_SOC:
        low_buckets[car.location].append(car)
    for bucket in list(high_buckets.values()) + list(low_buckets.values()):
        ordered = sorted(bucket, key=lambda c: (c.battery_SOC, -c.id))
        bucket.clear()
        bucket.extend(ordered)

    assert len(par_cd.Areas) == len(set(par_cd.Areas)), (
        f"par_cd.Areas 含重复 area id，会让同一个桶被遍历多次: {par_cd.Areas}"
    )
    bucket_keys = set(high_buckets) | set(low_buckets)
    unvisited = bucket_keys - set(par_cd.Areas)
    assert not unvisited, (
        f"这些 car.location 不在 par_cd.Areas 中，对应候选车会被静默跳过: {sorted(unvisited)}"
    )

    for area_index, area in enumerate(par_cd.Areas):
        operation_action = operation_action_list[area_index]

        area_cars_left_high_SOC = high_buckets[area]
        area_cars_left_low_SOC = low_buckets[area]

        RELOCATION_BIAS_WEIGHT = par_pearl.max_action * 2
        flow_bias = RELOCATION_BIAS_WEIGHT * delta

        original_demand_high = operation_action.high_SOC_relocation['origin']
        biased_demand_high = np.maximum(0, original_demand_high + flow_bias)

        original_demand_low = operation_action.low_SOC_relocation['origin']
        biased_demand_low = np.maximum(0, original_demand_low + flow_bias)

        execute_relocation_for_group(
            area_index=area_index,
            area_cars=area_cars_left_high_SOC,
            biased_demand=biased_demand_high,
            actual_net_flow=actual_net_flow,
            nearest_charging_SOC_Cost=nearest_charging_SOC_Cost
        )

        execute_relocation_for_group(
            area_index=area_index,
            area_cars=area_cars_left_low_SOC,
            biased_demand=biased_demand_low,
            actual_net_flow=actual_net_flow,
            nearest_charging_SOC_Cost=nearest_charging_SOC_Cost
        )

    total_relocatable_cars = len(period_cars_left_low_SOC) + len(period_cars_left_high_SOC)
    if total_relocatable_cars > 0:
        actual_net_flow_ratio = actual_net_flow / total_relocatable_cars
    else:
        actual_net_flow_ratio = np.zeros(par_cd.num_areas)

    penalty = np.mean((delta - actual_net_flow_ratio) ** 2)

    metric_idle_cars = 0
    metric_stranded_cars = 0
    metric_reloc_pending_cost = 0.0
    for car in Cars:
        if car.state == 0:
            metric_idle_cars += 1
            soc_need = par_cd.SOC_min + nearest_charging_SOC_Cost[area_to_index_map[car.location]]
            if car.battery_SOC < soc_need - 1e-9:
                metric_stranded_cars += 1
        if car.reloc_cost_pending is not None:
            metric_reloc_pending_cost += car.reloc_cost_pending[2]

    R_components = {
        "order": R_order,
        "relocation": R_relocation,
        "charge": R_charge,
        "wait": R_wait,
        "abandon": R_abandon,
    }
    R_components_list = {
        "order": R_order_list,
        "relocation": R_relocation_list,
        "charge": R_charge_list,
        "wait": R_wait_list,
        "abandon": R_abandon_list,
    }

    extra_metrics = {
        "wait_time": metric_total_wait_time,
        "charge_count": metric_charge_count,
        "order_count": metric_order_count,
        "order_charge_ratio": metric_order_count / metric_charge_count if metric_charge_count > 0 else 0,
        "charge_count_by_area": dict(metric_charge_count_by_area),
        "wait_time_by_area": dict(metric_wait_time_by_area),

        "order_total": len(period_orders),
        "abandon_count": metric_abandon_count,
        "served_rate": metric_order_count / len(period_orders) if period_orders else 0.0,
        "abandon_rate": metric_abandon_count / len(period_orders) if period_orders else 0.0,
        "unserved_backlog": max(0, len(period_orders) - metric_order_count - metric_abandon_count),

        "forced_charge_count": metric_forced_charge_count,
        "voluntary_charge_count": metric_charge_count - metric_forced_charge_count,
        "soc_delivered": metric_soc_delivered,
        "charge_minutes": metric_charge_minutes,
        "charge_energy_by_area": dict(metric_charge_area_energy),
        "reloc_candidates": total_relocatable_cars,
        "reloc_attempts": metric_reloc_attempts,
        "reloc_executed": metric_reloc_executed,
        "reloc_self_loop": metric_reloc_self_loop,
        "reloc_reach_failed": metric_reloc_reach_failed,
        "reloc_exec_rate": (metric_reloc_executed / metric_reloc_attempts
                            if metric_reloc_attempts > 0 else 0.0),
        "reloc_pending_cost": metric_reloc_pending_cost,
        "penalty": penalty,
        "idle_cars": metric_idle_cars,
        "stranded_cars": metric_stranded_cars,
    }

    return R, R_list, penalty, R_components, R_components_list, extra_metrics
