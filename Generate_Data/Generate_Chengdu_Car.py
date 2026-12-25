import csv
import os
from Class.Car import Car

SAVE_PATH = "Chengdu_data/Cars/New_Cars_Chengdu.csv"


def Import_Cars_Chengdu(path=SAVE_PATH):
    cars = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            car = Car()
            car.id = int(row["id"])
            car.location = int(row["location"])
            car.battery_SOC = float(row["battery_SOC"])
            cars.append(car)
    return cars
