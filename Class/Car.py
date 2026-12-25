from typing import Optional, Tuple


class Car:
    def __init__(self, id=0, location=0, timeline=0, battery_SOC=0, charging_waiting_time=0, charging_operation=None, state=0):
        self.id = id  # 车辆编号
        self.location = location  # 车辆位置
        self.order = []  # 已接订单 id 列表
        self.timeline = timeline  # 车辆时间
        self.battery_SOC = battery_SOC  # 电量
        self.charging_waiting_time = charging_waiting_time  # 充电站等待时间
        self.charging_operation: Optional[Tuple[int, int]] = charging_operation  # (充电站, 充电分钟)
        self.charging_start_soc: Optional[float] = None  # 插枪时的 SOC
        self.charging_start_time: Optional[float] = None  # 插枪时刻
        self.charge_decision_area: Optional[int] = None  # 发起本次充电的区域下标
        self.charge_forced: bool = False  # 本次充电是否为强制充电
        self.reloc_cost_pending: Optional[Tuple[float, float, float, int]] = None  # 待摊销的 relocation 成本
        self.state = state  # 车辆状态
        self.wait_time_list = []  # 排队记录
        self.charge_time_list = []  # 充电记录
