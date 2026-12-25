from Parameters import Parameters_CD
import itertools
from Loaddata import LoadData


par_cd = Parameters_CD()

loader = LoadData()
TravelDisMat, TravelSocCostMat, TravelTimeMat, TravelFareMat, TravelCostMat = loader.build_travel_matrices(
    area_order=par_cd.Areas,
)
par_cd.TravelDisMat = TravelDisMat
par_cd.TravelSocCostMat = TravelSocCostMat
par_cd.TravelTimeMat = TravelTimeMat
par_cd.TravelFareMat = TravelFareMat
par_cd.TravelCostMat = TravelCostMat

# 跨格均单，矩阵不变，import 时算一次。
_n_od = par_cd.num_areas - 1
AVG_FARE_FROM = [0.0] * par_cd.num_areas
AVG_COST_FROM = [0.0] * par_cd.num_areas
AVG_SOC_FROM = [0.0] * par_cd.num_areas
AVG_TIME_FROM = [0.0] * par_cd.num_areas
for i in range(par_cd.num_areas):
    fare_sum = cost_sum = soc_sum = time_sum = 0.0
    for j in range(par_cd.num_areas):
        if j == i:
            continue
        fare_sum += par_cd.TravelFareMat[i][j]
        cost_sum += par_cd.TravelCostMat[i][j]
        soc_sum += par_cd.TravelSocCostMat[i][j]
        time_sum += par_cd.TravelTimeMat[i][j]
    AVG_FARE_FROM[i] = fare_sum / _n_od
    AVG_COST_FROM[i] = cost_sum / _n_od
    AVG_SOC_FROM[i] = soc_sum / _n_od
    AVG_TIME_FROM[i] = time_sum / _n_od


def nearest_charging_from_task(new_task):
    station_idx = [i for i, e in enumerate(new_task) if e[0] > 0]
    charging_station_position = [par_cd.Areas[i] for i in station_idx]
    n = par_cd.num_areas
    nearest_charging_SOC_Cost = [0 for _ in range(n)]
    nearest_charging_position = [[] for _ in range(n)]
    for i in range(n):
        min_d = par_cd.TravelDisMat[i][station_idx[0]]
        first_j = station_idx[0]
        candidates = [par_cd.Areas[first_j]]
        for j in station_idx[1:]:
            d = par_cd.TravelDisMat[i][j]
            if d < min_d:
                min_d = d
                first_j = j
                candidates = [par_cd.Areas[j]]
            elif d == min_d:
                candidates.append(par_cd.Areas[j])
        nearest_charging_position[i] = candidates
        nearest_charging_SOC_Cost[i] = par_cd.TravelSocCostMat[i][first_j]
    return charging_station_position, nearest_charging_SOC_Cost, nearest_charging_position


def cal_charging_SOC(SOC_before, tau_pi):
    """
        根据充电前SOC、充电时间、分段充电速率等参数计算充电后SOC。

        返回：
        - 充入SOC电量
    """

    if SOC_before < par_cd.SOC_tilde:
        t1 = (par_cd.SOC_tilde - SOC_before) / par_cd.charging_p1
        t2 = (par_cd.SOC_max - par_cd.SOC_tilde) / par_cd.charging_p2

        if tau_pi <= t1:
            return par_cd.charging_p1 * tau_pi
        elif tau_pi <= t1 + t2:
            return par_cd.SOC_tilde + par_cd.charging_p2 * (tau_pi - t1) - SOC_before
        else:
            return par_cd.SOC_max - SOC_before
    else:
        t2 = (par_cd.SOC_max - SOC_before) / par_cd.charging_p2
        if tau_pi <= t2:
            return par_cd.charging_p2 * tau_pi
        else:
            return par_cd.SOC_max - SOC_before


