"""Definiciones de la celda 21 del notebook GPS 33c6a42, sin llamadas de ejecución."""
from contraste_cobertura import *
class GreedyNode:
    def __init__(self, name, lat, lon):
        self.name = name
        self.lat = lat
        self.lon = lon
        self.tasks = []

    def add_task(self, task):
        self.tasks.append(task)

    def distance_to(self, other):
        """
        Distancia GPS aproximada entre nodos en kilómetros.
        """

        radius_earth_km = 6371.0088

        lat1_rad = math.radians(self.lat)
        lon1_rad = math.radians(self.lon)
        lat2_rad = math.radians(other.lat)
        lon2_rad = math.radians(other.lon)

        delta_lat = lat2_rad - lat1_rad
        delta_lon = lon2_rad - lon1_rad

        a = (
            math.sin(delta_lat / 2.0) ** 2
            + math.cos(lat1_rad)
            * math.cos(lat2_rad)
            * math.sin(delta_lon / 2.0) ** 2
        )

        c = 2.0 * math.asin(math.sqrt(a))

        return radius_earth_km * c


class GreedyTask:
    def __init__(
        self,
        task_id,
        visual_search,
        material_transport,
        medical_assistance,
        personnel_transfer,
        optimal_time,
        effective_time,
        ineffective_time,
    ):
        self.task_id = task_id
        self.visual_search = visual_search
        self.material_transport = material_transport
        self.medical_assistance = medical_assistance
        self.personnel_transfer = personnel_transfer
        self.optimal_time = optimal_time
        self.effective_time = effective_time
        self.ineffective_time = ineffective_time
        self.is_completed = False
        self.completion_time = None

    def calculate_satisfaction(self, t_finish):
        return satisfaction(
            t_finish,
            tasks[self.task_id]
        )


    def calculate_benefit(self, t_finish):
        return task_benefit(
            self.task_id,
            t_finish
        )


class GreedyHelicopter:
    def __init__(
        self,
        hid,
        visual_search_capability,
        load_capacity,
        medical_capacity,
        passenger_limit,
        speed_kmh,
        position,
    ):
        self.helicopter_id = hid
        self.visual_search_capability = visual_search_capability

        self.initial_load_capacity = load_capacity
        self.initial_medical_capacity = medical_capacity
        self.initial_passenger_limit = passenger_limit

        self.load_capacity = load_capacity
        self.medical_capacity = medical_capacity
        self.passenger_limit = passenger_limit

        self.speed_kmh = speed_kmh
        self.position = position
        self.available_time = 0.0
        self.blocked = False

    def can_complete_task(self, task):
        return (
            (not task.visual_search or self.visual_search_capability)
            and self.load_capacity >= task.material_transport
            and self.medical_capacity >= task.medical_assistance
            and self.passenger_limit >= task.personnel_transfer
        )

    def execute_task(self, task, t_finish):
        self.load_capacity -= task.material_transport
        self.medical_capacity -= task.medical_assistance
        self.passenger_limit -= task.personnel_transfer

        task.is_completed = True
        task.completion_time = t_finish

        return task.calculate_benefit(t_finish)

    def return_to_base_and_recover(self, base_node):
        tau = self.position.distance_to(base_node) / self.speed_kmh * 60.0
        duration = tau + RECOVERY_TIME
    
        k_now = int(round(self.available_time / TIME_UNIT))
        k_finish = k_now + ceil_steps(duration, TIME_UNIT)
        
        self.available_time = time_from_step(k_finish, TIME_UNIT)
        self.position = base_node
        
        self.load_capacity = self.initial_load_capacity
        self.medical_capacity = self.initial_medical_capacity
        self.passenger_limit = self.initial_passenger_limit
        
        return tau, RECOVERY_TIME


def initialize_greedy_graph():
    node_map = {
        node_name: GreedyNode(
            node_name,
            coord[0],
            coord[1],
        )
        for node_name, coord in nodes.items()
    }

    base = node_map["Base"]

    greedy_tasks = {}
    for i, t in tasks.items():
        greedy_tasks[i] = GreedyTask(
            task_id=i,
            visual_search=t["visual"],
            material_transport=t["load"],
            medical_assistance=t["med"],
            personnel_transfer=t["pers"],
            optimal_time=t["t_opt"],
            effective_time=t["t_eff"],
            ineffective_time=t["t_ineff"],
        )

    for task_id, node_name in task_to_node.items():
        node_map[node_name].add_task(greedy_tasks[task_id])

    greedy_helos = []
    for h, p in helicopters.items():
        greedy_helos.append(
            GreedyHelicopter(
                hid=helo_to_int(h),
                visual_search_capability=p["visual"],
                load_capacity=p["load"],
                medical_capacity=p["med"],
                passenger_limit=p["pers"],
                speed_kmh=p["speed"],
                position=base,
            )
        )

    return list(node_map.values()), greedy_helos, greedy_tasks


def next_available_helo(helicopters_list):
    active = [h for h in helicopters_list if not h.blocked]
    if not active:
        return None
    return min(active, key=lambda h: (h.available_time, h.helicopter_id))


def solve_greedy_ttap(T_max=TMAX, verbose=True, rule="benefit"):
    """Fresh construction: benefit, or benefit/(flight to task + service)."""
    if rule not in {"benefit", "density_operational"}:
        raise ValueError("rule must be benefit or density_operational")
    method = "Greedy Benefit" if rule == "benefit" else "Greedy Density"
    t0 = time.perf_counter()
    greedy_nodes, greedy_helos, greedy_tasks = initialize_greedy_graph()
    node_map = {node.name: node for node in greedy_nodes}
    base = node_map["Base"]
    pending = set(greedy_tasks)
    rows = []

    def recover(helo):
        start_node, start = helo.position.name, helo.available_time
        flight = helo.position.distance_to(base) / helo.speed_kmh * 60.0
        finish = time_from_step(int(round(start / TIME_UNIT))
                               + ceil_steps(flight + RECOVERY_TIME, TIME_UNIT), TIME_UNIT)
        if finish > T_max + 1e-9:
            raise RuntimeError(method + ": mandatory return exceeds the mission horizon")
        helo.return_to_base_and_recover(base)
        rows.append({"Method": method, "Helo ID": helo.helicopter_id,
                     "Task ID": "Idle", "Start Node": start_node, "Node": "Base",
                     "Start Time": start, "Flight Time": flight, "Service Time": RECOVERY_TIME,
                     "Total Task Time": flight + RECOVERY_TIME, "Completion Time": helo.available_time,
                     "Benefit": 0., "Selection Score": 0., "Remaining Load": helo.load_capacity,
                     "Remaining Medical": helo.medical_capacity,
                     "Remaining Personnel": helo.passenger_limit, "Status": "Return/Recovery"})

    while pending:
        helo = next_available_helo(greedy_helos)
        if helo is None:
            break
        if helo.available_time >= T_max:
            helo.blocked = True
            continue
        start = helo.available_time
        k_now = int(round(start / TIME_UNIT))
        candidates = []
        for task_id in sorted(pending):
            task = greedy_tasks[task_id]
            if not helo.can_complete_task(task):
                continue
            node = node_map[task_to_node[task_id]]
            flight = helo.position.distance_to(node) / helo.speed_kmh * 60.0
            duration = flight + SERVICE_TIME
            finish = time_from_step(k_now + ceil_steps(duration, TIME_UNIT), TIME_UNIT)
            return_flight = node.distance_to(base) / helo.speed_kmh * 60.0
            recovery_finish = time_from_step(int(round(finish / TIME_UNIT))
                                             + ceil_steps(return_flight + RECOVERY_TIME, TIME_UNIT), TIME_UNIT)
            if finish > T_max or recovery_finish > T_max:
                continue
            benefit = task.calculate_benefit(finish)
            if benefit <= ZERO_BENEFIT_TOL:
                continue
            score = benefit if rule == "benefit" else benefit / duration
            candidates.append((score, benefit, finish, task_id, flight, duration))
        if not candidates:
            if helo.position is base:
                helo.blocked = True
            else:
                recover(helo)
            continue
        score, benefit, finish, task_id, flight, duration = min(
            candidates, key=lambda x: (-x[0], -x[1], x[2], x[3]))
        task = greedy_tasks[task_id]
        start_node = helo.position.name
        helo.position = node_map[task_to_node[task_id]]
        helo.available_time = finish
        helo.execute_task(task, finish)
        pending.remove(task_id)
        rows.append({"Method": method, "Helo ID": helo.helicopter_id, "Task ID": task_id,
                     "Start Node": start_node, "Node": helo.position.name, "Start Time": start,
                     "Flight Time": flight, "Service Time": SERVICE_TIME, "Total Task Time": duration,
                     "Completion Time": finish, "Benefit": benefit, "Selection Score": score,
                     "Remaining Load": helo.load_capacity, "Remaining Medical": helo.medical_capacity,
                     "Remaining Personnel": helo.passenger_limit, "Status": "Task Executed",
                     "Priority Class": tasks[task_id]["priority_class"],
                     "Task Weight": tasks[task_id]["weight"],
                     "Temporal Satisfaction": task.calculate_satisfaction(finish)})
        if verbose:
            print(f"{method}: H{helo.helicopter_id} -> T{task_id}, finish={finish:.1f}, benefit={benefit:.6f}")

    for helo in greedy_helos:
        if helo.position is not base:
            recover(helo)
    columns = ["Method", "Helo ID", "Task ID", "Start Node", "Node", "Start Time", "Flight Time",
               "Service Time", "Total Task Time", "Completion Time", "Benefit", "Selection Score",
               "Remaining Load", "Remaining Medical", "Remaining Personnel", "Status",
               "Priority Class", "Task Weight", "Temporal Satisfaction"]
    frame = pd.DataFrame(rows, columns=columns).sort_values(
        ["Completion Time", "Helo ID"], kind="stable").reset_index(drop=True)
    executed = frame[frame["Status"].eq("Task Executed")]
    completed = executed["Task ID"].astype(int).tolist()
    summary = {"method": method, "benefit": float(executed["Benefit"].sum()),
               "completed_tasks": len(completed), "uncompleted_tasks": sorted(set(tasks) - set(completed)),
               "runtime_sec": time.perf_counter() - t0, "optimal": False,
               "has_incumbent": True, "solver_message": "Constructive heuristic", "mip_gap": None,
               "rule": rule, "objective_mode": OBJECTIVE_MODE}
    validate_route_schedule(frame, method)
    return frame, summary, executed["Completion Time"].tolist(), executed["Benefit"].tolist()


def validate_route_schedule(frame, method):
    """Check both policies and the decoded MILP against the same mission rules."""
    if frame.empty:
        return True
    executed = frame[frame["Status"].eq("Task Executed")]
    if executed["Task ID"].duplicated().any():
        raise AssertionError(method + ": a task was executed twice")
    for helo_id, group in frame.groupby("Helo ID"):
        h = helo_to_str(helo_id)
        position, clock = "Base", 0.
        remaining = {key: helicopters[h][key] for key in ("load", "med", "pers")}
        for _, row in group.sort_values("Completion Time", kind="stable").iterrows():
            flight = travel_time_minutes(h, position, row["Node"])
            finish = time_from_step(int(round(clock / TIME_UNIT))
                                    + ceil_steps(flight + row["Service Time"], TIME_UNIT), TIME_UNIT)
            assert np.isclose(row["Flight Time"], flight, atol=1e-8), method
            assert np.isclose(row["Completion Time"], finish, atol=1e-8), method
            assert finish <= TMAX + 1e-8, method
            if row["Status"] == "Task Executed":
                i = int(row["Task ID"])
                assert task_to_node[i] == row["Node"], method
                assert can_execute_task_by_resources(h, i, remaining["load"], remaining["med"], remaining["pers"]), method
                assert np.isclose(row["Service Time"], SERVICE_TIME), method
                assert np.isclose(row["Benefit"], task_benefit(i, finish), atol=1e-8), method
                for key in remaining:
                    remaining[key] -= tasks[i][key]
            else:
                assert row["Node"] == "Base" and np.isclose(row["Service Time"], RECOVERY_TIME), method
                assert abs(row["Benefit"]) < 1e-10, method
                remaining = {key: helicopters[h][key] for key in remaining}
            for key, column in [("load", "Remaining Load"), ("med", "Remaining Medical"), ("pers", "Remaining Personnel")]:
                assert remaining[key] >= 0 and np.isclose(row[column], remaining[key]), method
            position, clock = row["Node"], finish
        assert position == "Base", method + ": route does not finish at Base"
    return True


