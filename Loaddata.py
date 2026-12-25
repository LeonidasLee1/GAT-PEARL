"""
统一读取 Chengdu_data 下的区域、车辆、订单、行驶距离、时间、SOC、票价与成本。
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from Class.Car import Car
from Class.Order import Order


def data_root() -> Path:
    return Path(os.environ["PAR_DATA_ROOT"]) if "PAR_DATA_ROOT" in os.environ else Path("Chengdu_data")


def make_data_paths() -> DataPaths:
    root = data_root()
    cars = Path(os.environ["CARS_CSV"]) if "CARS_CSV" in os.environ else root / "Cars" / "New_Cars_Chengdu.csv"
    orders_dir = Path(os.environ["ORDERS_DIR"]) if "ORDERS_DIR" in os.environ else root / "Orders_Medium"
    return DataPaths(
        areas=root / "Selected_Areas.csv",
        cars=cars,
        orders=orders_dir / "task_000_orders.csv",
        travel_distance=root / "TravelDistance.csv",
        travel_time=root / "TravelTime.csv",
        travel_soc_cost=root / "TravelSocCost.csv",
        travel_fare=root / "TravelFare.csv",
        travel_cost=root / "TravelCost.csv",
    )


@dataclass
class DataPaths:
    areas: Path = Path("Chengdu_data/Selected_Areas.csv")
    cars: Path = Path("Chengdu_data/Cars/New_Cars_Chengdu.csv")
    orders: Path = Path("Chengdu_data/Orders_Medium/task_000_orders.csv")
    travel_distance: Path = Path("Chengdu_data/TravelDistance.csv")
    travel_time: Path = Path("Chengdu_data/TravelTime.csv")
    travel_soc_cost: Path = Path("Chengdu_data/TravelSocCost.csv")
    travel_fare: Path = Path("Chengdu_data/TravelFare.csv")
    travel_cost: Path = Path("Chengdu_data/TravelCost.csv")


class LoadData:
    def __init__(self, paths: DataPaths | None = None) -> None:
        self.paths = paths if paths is not None else make_data_paths()
        self.area_rows: List[dict] = []
        self.car_rows: List[dict] = []
        self.order_rows: List[dict] = []
        self.travel_rows: List[dict] = []
        self.travel_time_rows: List[dict] = []
        self.travel_soc_cost_rows: List[dict] = []
        self.travel_fare_rows: List[dict] = []
        self.travel_cost_rows: List[dict] = []
        self.h3_to_areaid: Dict[str, int] = {}
        self.areaid_to_h3: Dict[int, str] = {}

    @staticmethod
    def _read_csv(path: Path) -> List[dict]:
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return list(reader)

    def load_selected_areas(self) -> List[dict]:
        self.area_rows = self._read_csv(self.paths.areas)
        self.h3_to_areaid = {}
        self.areaid_to_h3 = {}
        for row in self.area_rows:
            h3idx = (row.get("h3idx") or row.get("h3idx_7") or row.get("h3_index") or "").strip()
            areaid_str = (row.get("areaid") or row.get("Area") or row.get("area") or "").strip()
            if not areaid_str:
                continue
            areaid = int(areaid_str)
            self.h3_to_areaid[h3idx] = areaid
            self.areaid_to_h3[areaid] = h3idx
        return self.area_rows

    def load_selected_cars(self) -> List[dict]:
        self.car_rows = self._read_csv(self.paths.cars)
        return self.car_rows

    def load_selected_orders(self) -> List[dict]:
        self.order_rows = self._read_csv(self.paths.orders)
        return self.order_rows

    def load_selected_travel_distance(self) -> List[dict]:
        self.travel_rows = self._read_csv(self.paths.travel_distance)
        return self.travel_rows

    def load_selected_travel_time(self) -> List[dict]:
        self.travel_time_rows = self._read_csv(self.paths.travel_time)
        return self.travel_time_rows

    def load_selected_travel_soc_cost(self) -> List[dict]:
        self.travel_soc_cost_rows = self._read_csv(self.paths.travel_soc_cost)
        return self.travel_soc_cost_rows

    def load_selected_travel_fare(self) -> List[dict]:
        self.travel_fare_rows = self._read_csv(self.paths.travel_fare)
        return self.travel_fare_rows

    def load_selected_travel_cost(self) -> List[dict]:
        self.travel_cost_rows = self._read_csv(self.paths.travel_cost)
        return self.travel_cost_rows

    def load_all(self) -> None:
        self.load_selected_areas()
        self.load_selected_cars()
        self.load_selected_orders()
        self.load_selected_travel_distance()
        self.load_selected_travel_time()
        self.load_selected_travel_soc_cost()
        self.load_selected_travel_fare()
        self.load_selected_travel_cost()

    def to_car_objects(self) -> List[Car]:
        if not self.car_rows:
            self.load_selected_cars()

        cars: List[Car] = []
        for row in self.car_rows:
            cars.append(
                Car(
                    id=int(row["id"]),
                    location=int(row["location"]),
                    battery_SOC=int(row["battery_SOC"]),
                )
            )
        return cars

    def to_order_objects(self) -> List[Order]:
        if not self.order_rows:
            self.load_selected_orders()

        orders: List[Order] = []
        for row in self.order_rows:
            pickup_time = int(row["pickup_time"])
            orders.append(
                Order(
                    id=int(row["id"]),
                    pickup=int(row["pickup"]),
                    deliver=int(row["deliver"]),
                    pickup_time=pickup_time,
                    pickup_time_waiting=pickup_time,
                    abandon_time=int(row["abandon_time"]),
                )
            )
        return orders

    def build_travel_matrices(
        self,
        area_order: Optional[Sequence[int]] = None,
    ) -> Tuple[
        List[List[int]],
        List[List[int]],
        List[List[int]],
        List[List[float]],
        List[List[float]],
    ]:
        if not self.travel_rows:
            self.load_selected_travel_distance()
        if not self.travel_time_rows:
            self.load_selected_travel_time()
        if not self.travel_soc_cost_rows:
            self.load_selected_travel_soc_cost()
        if not self.travel_fare_rows:
            self.load_selected_travel_fare()
        if not self.travel_cost_rows:
            self.load_selected_travel_cost()
        if not self.areaid_to_h3:
            self.load_selected_areas()

        if area_order is not None:
            ordered_areaids = list(area_order)
            missing = [aid for aid in ordered_areaids if aid not in self.areaid_to_h3]
            if missing:
                raise ValueError(f"area_order contains unknown area ids: {missing}")
        else:
            ordered_areaids = sorted(self.areaid_to_h3.keys())

        n = len(ordered_areaids)
        dis = [[0 for _ in range(n)] for _ in range(n)]
        soc = [[0 for _ in range(n)] for _ in range(n)]
        tmat = [[0 for _ in range(n)] for _ in range(n)]
        fare = [[0.0 for _ in range(n)] for _ in range(n)]
        cost = [[0.0 for _ in range(n)] for _ in range(n)]

        areaid_to_index = {aid: idx for idx, aid in enumerate(ordered_areaids)}
        time_lookup = {
            (int(row["area1"]), int(row["area2"])): int(row["time"])
            for row in self.travel_time_rows
        }
        soc_lookup = {
            (int(row["area1"]), int(row["area2"])): int(row["soccost"])
            for row in self.travel_soc_cost_rows
        }
        fare_lookup = {
            (int(row["area1"]), int(row["area2"])): float(row["fare"])
            for row in self.travel_fare_rows
        }
        cost_lookup = {
            (int(row["area1"]), int(row["area2"])): float(row["cost"])
            for row in self.travel_cost_rows
        }

        for row in self.travel_rows:
            i_raw = int(row["area1"])
            j_raw = int(row["area2"])
            d = int(row["distance"])
            i = areaid_to_index[i_raw]
            j = areaid_to_index[j_raw]
            pair = (i_raw, j_raw)
            dis[i][j] = d
            soc[i][j] = soc_lookup[pair]
            tmat[i][j] = time_lookup[pair]
            fare[i][j] = fare_lookup[pair]
            cost[i][j] = cost_lookup[pair]
        return dis, soc, tmat, fare, cost


def main() -> None:
    loader = LoadData()
    loader.load_all()
    cars = loader.to_car_objects()
    orders = loader.to_order_objects()
    dis, soc, tmat, fare, cost = loader.build_travel_matrices()
    print(
        f"Load success: areas={len(loader.area_rows)}, cars={len(cars)}, "
        f"orders={len(orders)}, travel_rows={len(loader.travel_rows)}, "
        f"travel_time_rows={len(loader.travel_time_rows)}, "
        f"soc_rows={len(loader.travel_soc_cost_rows)}, "
        f"fare_rows={len(loader.travel_fare_rows)}, cost_rows={len(loader.travel_cost_rows)}, "
        f"mat_n={len(dis)} time01={tmat[0][1]} fare01={fare[0][1]} "
        f"cost01={cost[0][1]} soc01={soc[0][1]}"
    )


if __name__ == "__main__":
    main()
