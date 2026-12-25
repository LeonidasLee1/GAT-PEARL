import ast
import math
import os
import itertools
import csv
from pathlib import Path


def generate_all_combinations(num_areas, possible_station_counts=[4, 5, 6]):
    tasks = []
    positions = range(num_areas)

    for k in possible_station_counts:
        for combo in itertools.combinations(positions, k):
            task = [[0, 0, 0] for _ in range(num_areas)]
            for idx in combo:
                task[idx] = [1, 50, 0]
            tasks.append(task)
    return tasks


def load_tasks_from_split_csv(path, num_areas, piles=50):
    by_id = {}
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tid = int(row["task_id"])
            idxs = ast.literal_eval(row["station_indices"])
            task = [[0, 0, 0] for _ in range(num_areas)]
            for i in idxs:
                i = int(i)
                task[i] = [1, piles, 0]
            by_id[tid] = task
    n = max(by_id) + 1
    if set(by_id) != set(range(n)):
        raise ValueError(f"{path} task_id 必须连续覆盖 0..{n - 1}，实际 {sorted(by_id)}")
    return [by_id[i] for i in range(n)]


class Parameters_CD:
    def __init__(self):
        """
            模型参数
        """
        self.start_time = 14  # 班次从 14:00 起计（分钟 0 对应 14:00）

        # 运营班次 14:00–22:00：32 个 15 分钟 period；period 内按 1 分钟 duration 推进。
        self.num_periods = 8 * 4
        self.period_length = 15  # period 长度（min）
        self.Periods = [[i * self.period_length, i * self.period_length + self.period_length] for i in range(self.num_periods)]
        self.duration_length = 1  # 一个duration是1min
        self.num_durations = int(self.num_periods * self.period_length / self.duration_length)
        self.num_durations_one_period = int(self.period_length / self.duration_length)
        self.Durations = [[i * self.duration_length, (i + 1) * self.duration_length] for i in range(self.num_durations)]

        self.Areas = self._load_selected_areas_or_default()
        self.num_areas = len(self.Areas)

        self.hex_length = 1.406475763  # 六边形网格的边长（km）
        self.center_length = self.hex_length * math.sqrt(3)  # 六边形网格中心点的距离（km）
        self.car_speed = 366.94017614082884  # 车辆在节点之间的行驶速度（m/min）
        # TravelTime.csv = TravelDistance.csv 的 hop × hex_time；仿真读 CSV，不在这里现场相乘。
        self.hex_time = 10

        self.num_cars = int(os.environ["PAR_NUM_CARS"]) if "PAR_NUM_CARS" in os.environ else 400
        self.car_state_list = [0, 1, 2, 3, 4, 5]  # 车辆当前可能会处于的状态，available、order、relocation、pre_charging, charging、waiting对应0，1，2，3，4, 5
        self.vehicle_type = 2  # 电量分桶数：阈值 = SOC_max / vehicle_type，两桶（低/高 SOC）
        self.ca = 15
        self.cw = 0.5
        self.cc = 0.5
        self.cq = 1

        self.SOC_max = 30  # 车辆最大电量
        self.SOC_min = 1  # 车辆最低电量
        self.SOC_tilde = 24  # 充电拐点电量
        self.charging_p1 = 0.6  # 拐点前充电速率
        self.charging_p2 = 0.2  # 拐点后充电速率
        self.SOC_cost_factor = 1  # 相邻一跳耗电 1 SOC

        self.charging_time = [15, 30]  # 充电动作对应的充电时间
        self.num_incoming_periods = 5
        self.student_relocation_p_coef = 1
        self.student_charging_p_coef = 5
        self.num_base_piles = 10
        self.student_N_coef = 3

        self.ran_orders = 0

        if "TASK_SPLIT_CSV" in os.environ:
            self.tasks = load_tasks_from_split_csv(os.environ["TASK_SPLIT_CSV"], self.num_areas)
        else:
            self.tasks = generate_all_combinations(self.num_areas, possible_station_counts=[5])

        # 当前任务集出现过的 (站数, 桩数) 组合。
        self.task_station_pile_pairs = sorted({
            (sum(1 for cell in task if cell[0]), max((cell[1] for cell in task if cell[0]), default=0))
            for task in self.tasks
        })

        self.TravelDisMat = []  # 区域距离矩阵（hop）
        self.TravelTimeMat = []  # 区域车辆行驶时间矩阵（min），来自 TravelTime.csv
        self.TravelSocCostMat = []  # 跨区 SOC 消耗，来自 TravelSocCost.csv
        self.TravelFareMat = []  # 乘客票价（元），来自 TravelFare.csv；调价再乘 (1+p)
        self.TravelCostMat = []  # 行驶成本（元），来自 TravelCost.csv

        self.alpha_order_high = 50
        self.alpha_order_low = 50
        self.alpha_charge_high = 25
        self.alpha_charge_low = 25

        self.price_affects_revenue = (
            os.environ.get("PRICE_AFFECTS_REVENUE", "0") != "0"
        )

    @staticmethod
    def _load_selected_areas_or_default():
        if "PAR_DATA_ROOT" in os.environ:
            areas_csv = Path(os.environ["PAR_DATA_ROOT"]) / "Selected_Areas.csv"
        else:
            areas_csv = Path("Chengdu_data/Selected_Areas.csv")
            if not areas_csv.exists():
                areas_csv = Path("data/selected_data/selected_areas.csv")
        if areas_csv.exists():
            areas = []
            with areas_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        area_str = (row.get("areaid") or row.get("Area") or row.get("area") or "").strip()
                        if area_str:
                            areas.append(int(area_str))
                    except ValueError:
                        continue
            if areas:
                return areas

        raise FileNotFoundError("未找到 Chengdu_data/Selected_Areas.csv")

par_cd = Parameters_CD()


class Parameters_PEARL:
    def __init__(self):
        self.num_iterations = int(os.environ.get("PAR_NUM_ITERATIONS") or 1000)  # 外层迭代次数
        self.num_sample_tasks = 1  # 每次迭代要收集的抽样任务数
        self.num_meta_grads = 3  # 一次外层迭代的元梯度步数
        self.meta_batch_size = 16  # 元批次中的任务数
        self.batch_size = 32  # 上下文 / 转移采样的 batch 大小
        self.max_iter = 1  # 单个环境一次采集的迭代数
        self.max_buffer_size = 128  # 共享图 RL buffer 每任务上限
        self.encoder_buffer_max_size = 64  # encoder 上下文 buffer 上限
        self.max_task_buffers = 30  # 任务子 buffer 的 LRU 上限
        self.buffer_initial_capacity = 32  # 子回放池首次分配容量

        self.lambda_penalty = 1e3  # Central 净流量偏差惩罚系数

        self.train_orders_file_mod = 100  # 训练时按迭代轮换需求 realization 的周期
        self.eval_orders_file_id = 0  # 评估时使用的需求 realization 编号

        self.gamma = 1.0  # 折扣因子
        self.kl_lambda_start = 0.0  # encoder KL 权重退火起点
        self.kl_lambda_end = 0.02  # encoder KL 权重退火终点
        self.kl_anneal_epochs = 1000  # KL 权重线性退火的外层迭代窗口
        self.qf_lr = 3 * 1e-4  # critic 学习率
        self.encoder_lr = 1 * 1e-4  # encoder 学习率
        self.policy_lr = 3 * 1e-4  # actor 学习率
        self.alpha_lr = 1 * 1e-4  # 熵温度学习率
        self.target_entropy_rate = 1  # 目标熵相对动作维的倍率
        self.target_entropy_scale = 0.1  # 目标熵的额外缩放
        self.alpha_init = 0.05  # 熵温度初值
        self.alpha_min = 1e-3  # 熵温度下界
        self.alpha_max = 10.0  # 熵温度上界
        self.encoder_clip_norm = 100.0  # encoder 梯度裁剪上限
        self.policy_qf_clip_norm = 20.0  # actor / critic 梯度裁剪上限
        self.area_log_sig_min = float(os.environ.get("AREA_LOG_SIG_MIN", -20))  # Area 策略 log_std 下界
        self.area_log_sig_max = float(os.environ.get("AREA_LOG_SIG_MAX", 2))  # Area 策略 log_std 上界
        self.ft_area_policy_lr = float(os.environ.get("FT_AREA_POLICY_LR", 3e-5))  # few-shot 时 Area actor 学习率
        self.ft_area_qf_lr = float(os.environ.get("FT_AREA_QF_LR", 3e-5))  # few-shot 时 Area critic 学习率
        self.log_alpha_min = math.log(1e-3)  # log_alpha 下界
        self.log_alpha_max = math.log(10.0)  # log_alpha 上界

        self.save_exp_name: str | None = None  # 保存用实验名
        self.save_file_name = os.environ.get("PAR_TRAIN_SAVE_FILE") or None  # 保存用目录名
        self.load_exp_name = os.environ.get("PAR_TRAIN_LOAD_EXP") or None  # 加载用实验名
        self.load_file_name = os.environ.get("PAR_TRAIN_LOAD_FILE") or None  # 加载用目录名
        self.load_ckpt_num = os.environ.get("PAR_TRAIN_LOAD_TAG") or 0  # 要加载的 ckpt 标签
        self.start_iteration = int(os.environ.get("PAR_TRAIN_START_ITER") or 0)  # 断点续训的起始外层迭代号
        self.seed = int(os.environ.get("PAR_SEED") or 0)  # 全局随机种子

        self.max_action = 15  # tanh 动作映射到配额 origin 的半幅
        self.num_layers = 1  # MLP 隐层数
        self.state_period_num = 5  # 观测里 period 下标特征的重复次数
        self.observ_dim_multiagent = 2 * par_cd.num_areas + 28  # 每区观测维度
        self.latent_dim = 32  # encoder 的任务变量 z 的维度
        self.encoder_input_dim = (
            self.observ_dim_multiagent * par_cd.num_areas + 6 * par_cd.num_areas + 1
        )  # encoder 每步输入维度
        self.encoder_output_dim = self.latent_dim * 2  # encoder 输出维度（均值与方差）
        self.reward_norm_ratio = 1 * 1e4   # 全站收益归一化尺度
        self.area_reward_rescale = True  # 为真时 Area 奖励再按区域数放大

        self.gat_hidden_dim = 16  # GAT 隐层维度
        self.gat_num_heads = 8  # GAT 注意力头数
        self.dropout = 0.2  # GAT dropout
        self.alpha = 0.2  # GAT 负斜率


par_pearl = Parameters_PEARL()
