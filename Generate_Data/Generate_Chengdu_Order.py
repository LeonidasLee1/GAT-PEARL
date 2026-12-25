import csv
import os
from Class.Order import Order
from Parameters import Parameters_CD

par_cd = Parameters_CD()


def Import_Orders_Chengdu_New(scenario, file_id=0):
    Orders = []
    orders_dir = os.environ["ORDERS_DIR"] if "ORDERS_DIR" in os.environ else f"Chengdu_data/Orders_{scenario}"
    file_name = f"{orders_dir}/task_{file_id:03d}_orders.csv"
    with open(file_name, 'r', encoding='utf-8-sig', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            pickup = int(row['pickup'])
            deliver = int(row['deliver'])
            pickup_time = float(row['pickup_time'])
            if pickup in par_cd.Areas and deliver in par_cd.Areas:
                order = Order(
                    id=int(row['id']),
                    pickup=pickup,
                    deliver=deliver,
                    pickup_time=pickup_time,
                    pickup_time_waiting=pickup_time,
                    abandon_time=float(row['abandon_time']),
                )
                Orders.append(order)
    return Orders
