class Order:
    def __init__(self, id=0, pickup=0, deliver=0, pickup_time=0, pickup_time_waiting=0, abandon_time=0, pickup_flag=0, abandon_flag=0, base_score=0):
        self.id = id  # 订单编号
        self.pickup = pickup  # 上车地点
        self.deliver = deliver  # 下车地点
        self.pickup_time = pickup_time  # 初始上车时间
        self.pickup_time_waiting = pickup_time_waiting  # 等待后的上车时间
        self.abandon_time = abandon_time  # 放弃时间
        self.pickup_flag = pickup_flag  # 是否已接单
        self.abandon_flag = abandon_flag  # 是否已放弃
        self.base_score = base_score  # 接单基础打分
        self.adjust_score_high_SOC = base_score  # 高电量车接单打分
        self.adjust_score_low_SOC = base_score  # 低电量车接单打分
