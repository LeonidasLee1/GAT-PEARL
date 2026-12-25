class Operation_Action:
    def __init__(self):
        self.low_SOC_matching = {
            "origin": [],
            "dynamic": []
        }  # 低电量车的matching策略
        self.low_SOC_relocation = {
            "origin": [],
            "dynamic": []
        }  # 低电量车的relocation策略
        self.low_SOC_charging = {
            "origin": [],
            "dynamic": []
        }  # 低电量车的charging策略
        self.high_SOC_matching = {
            "origin": [],
            "dynamic": []
        }  # 高电量车的matching策略
        self.high_SOC_relocation = {
            "origin": [],
            "dynamic": []
        }  # 高电量车的relocation策略
        self.high_SOC_charging = {
            "origin": [],
            "dynamic": []
        }  # 高电量车的charging策略


class Charging_Need:
    def __init__(self, charging_area=0, charging_time=0, base_score=0):
        self.charging_area = charging_area
        self.charging_time = charging_time
        self.base_score = base_score  # duration 里这次充电的基础打分
