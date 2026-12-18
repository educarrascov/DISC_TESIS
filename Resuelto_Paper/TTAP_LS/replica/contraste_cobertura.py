"""Prueba emparejada de cobertura y beneficio en el caso publicado de Talcahuano.
Fuente: educarrascov/DISC_TESIS, commit 33c6a420b045694ffdc8a16dec9f4e40f6136fc8,
Resuelto_Paper/20260829_TTAP_ambosMetodos_GPS_Impacto_Estandarizado.ipynb.
Las definiciones de la instancia/red (celdas 4, 6, 8 y 23; índice inicial 0) se conservan.
Se omiten mapas, salidas de pantalla y red. No representa el algoritmo de otro artículo.
Módulo de datos y construcción de la red. No resuelve al importar o ejecutar.
Dependencias: numpy, scipy, pandas. El solver se invoca por scipy.optimize.milp.
"""
from pathlib import Path
from collections import defaultdict, deque
import json, math, time, os, sys
import numpy as np, pandas as pd, scipy
from scipy.sparse import coo_matrix
from scipy.optimize import Bounds, LinearConstraint, milp
def display(*a): pass
# El TTAP consiste en asignar helicópteros heterogéneos a tareas
# distribuidas espacialmente, maximizando el beneficio operacional
# acumulado bajo restricciones de:
#
# - compatibilidad helicóptero-tarea;
# - capacidades de carga, atención médica y traslado de personal;
# - tiempo de vuelo;
# - tiempo de servicio;
# - retorno a base y recuperación;
# - horizonte temporal;
# - ejecución única de cada tarea.
#
# En esta instancia estática:
# todas las tareas están disponibles desde t = 0.
#
# Beneficio humanitario temporal normalizado:
#
# b_i(t) = [w_i * eta_i * S_i(t)] / sum_j(w_j * eta_j)
#
# donde:
#
# eta_i = r_i / R_c(i) es el impacto humanitario normalizado;
# w_i es el peso de la clase de prioridad de la tarea;
# r_i es el impacto físico de la tarea y R_c(i) su referencia por clase;
#
# S_i(t) = 1, si t <= t_opt_i
# S_i(t) = 0, si t >= t_ineff_i
# Entre umbrales se usa la logística anclada implementada en satisfaction:
# S_i(t_opt)=1, S_i(t_eff)=0.5 y S_i(t_ineff)=0.
#
# ============================================================

SERVICE_TIME = 6.0
RECOVERY_TIME = 2.0
TMAX = 200.0
ALPHA = 0.1

USE_PRIORITY_WEIGHTS = True

PRIORITY_WEIGHTS = {
    "medical": 2.0,
    "personnel": 1.5,
    "cargo": 1.0,
}

# Referencias fijas de A y B para hacer eta_i adimensional y comparable.
IMPACT_REFERENCES = {
    "medical": 3.0,      # personas evacuadas médicamente
    "personnel": 3.0,    # personas transportadas
    "cargo": 500.0,      # kg entregados
}

EFFECTIVE_SATISFACTION_THRESHOLD = 0.5

# Discretización temporal del modelo exacto
TIME_UNIT = 1.0

# Criterio para no seleccionar tareas sin beneficio.
# Si una tarea tiene beneficio 0, no se considera útil para el greedy.
ZERO_BENEFIT_TOL = 0.0

# Escala común para gráficos de beneficio acumulado
BENEFIT_Y_MIN = 0.0
BENEFIT_Y_MAX = 0.70
BENEFIT_Y_STEP = 0.05


# Objetivo primary: sólo el resultado de la clase principal recibe beneficio.
# Multidimensional: pacientes, pasajeros no médicos y suministros son outputs distintos.
OBJECTIVE_MODE = 'primary'
if OBJECTIVE_MODE not in {'primary', 'multidimensional'}:
    raise ValueError('OBJECTIVE_MODE must be primary or multidimensional')
RUN_GIS_MAPS = False
EXACT_TIME_LIMIT = 180.0  # Segundos solicitados al solver; preparación se mide aparte.
EXACT_MIP_REL_GAP = 1e-6
PNG_DPI = 2000

N_DEMAND_NODES = 7      # opciones recomendadas: 4 o 7
N_HELICOPTERS = 6       # opciones recomendadas: 4 o 6
N_TASKS = 30            # opciones: 20 o 30

SCENARIO_NAME = f"GPS_{N_DEMAND_NODES}areas_{N_HELICOPTERS}helos_{N_TASKS}tasks"

# Carpeta para guardar figuras del escenario
FIGURES_DIR = os.path.join("figures_ttap_GPS", SCENARIO_NAME + "_" + OBJECTIVE_MODE + "_three_methods")
# Sin exportaciones GIS.

# ============================================================
# Nodos GPS
# ============================================================

GPS_NODES_FULL = {
    "Base": (-36.69111351421891, -73.0478599920742),
    "A": (-36.70062541801277, -73.12141380985622), # Cancha Colegio Arturo Prat
    "B": (-36.738871104828384, -73.1102591903089), # Estacionamiento Hospital Higueras
    "C": (-36.75513285670206, -73.10765044444817), # Estadio Cap Huachipato
    "D": (-36.78339332263817, -73.09259088926588), # Club Hípico
    "E": (-36.784954466865976, -73.05085478019805), # Colegio Kingston College
    "F": (-36.83173804040988, -73.06322287960043), # Parque Bicentenario
    "G": (-36.81499794336835, -73.02359653839595), # Estadio Ester Roa
}

DEMAND_NODE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]


def build_active_nodes(n_demand_nodes):
    if n_demand_nodes < 1 or n_demand_nodes > len(DEMAND_NODE_ORDER):
        raise ValueError(
            f"n_demand_nodes debe estar entre 1 y {len(DEMAND_NODE_ORDER)}"
        )

    active_names = ["Base"] + DEMAND_NODE_ORDER[:n_demand_nodes]

    active_nodes = {
        name: GPS_NODES_FULL[name]
        for name in active_names
    }

    return active_names, active_nodes


ACTIVE_NODE_NAMES, nodes = build_active_nodes(N_DEMAND_NODES)

# ============================================================
# Tareas base
# ============================================================

BASE_TASK_ROWS = [
    # task_id, visual_required, load, med, pers, t_opt, t_eff, t_ineff
    (1,  True,  200, 2, 1, 20, 40, 60),
    (2,  False, 300, 1, 2, 15, 30, 50),
    (3,  True,  100, 3, 0, 10, 25, 40),
    (4,  False, 200, 0, 3, 30, 50, 70),
    (5,  True,  150, 1, 1, 25, 45, 60),
    (6,  True,  100, 3, 0, 10, 25, 120),
    (7,  False, 400, 0, 3, 30, 50, 90),
    (8,  True,  150, 1, 1, 25, 45, 100),
    (9,  True,  200, 2, 1, 20, 40, 60),
    (10, False, 300, 1, 2, 15, 30, 50),
    (11, True,  100, 3, 0, 10, 25, 40),
    (12, False, 200, 0, 3, 30, 50, 70),
    (13, True,  150, 1, 1, 25, 45, 60),
    (14, True,  100, 3, 0, 10, 25, 120),
    (15, False, 400, 0, 3, 30, 50, 90),
    (16, True,  150, 1, 1, 25, 45, 100),
    (17, True,  150, 1, 1, 25, 45, 60),
    (18, True,  100, 3, 0, 10, 25, 120),
    (19, False, 400, 0, 3, 30, 50, 90),
    (20, True,  150, 1, 1, 25, 45, 100),
]

# Asignación espacial original de las 20 tareas base
BASE_TASK_TO_NODE = {}

for i in [1, 2, 9, 10]:
    BASE_TASK_TO_NODE[i] = "A"

for i in [3, 8, 7, 11, 12, 13, 14]:
    BASE_TASK_TO_NODE[i] = "B"

for i in [5, 6, 15, 16]:
    BASE_TASK_TO_NODE[i] = "C"

for i in [4, 17, 18, 19, 20]:
    BASE_TASK_TO_NODE[i] = "D"


def build_task_rows(n_tasks):
    """
    Construye el conjunto de tareas.
    - Si n_tasks = 20, usa exactamente las 20 tareas base.
    - Si n_tasks = 30, mantiene intactas las 20 tareas base
      y agrega 10 tareas nuevas replicando los perfiles de T1-T10.
    """

    if n_tasks not in [20, 30]:
        raise ValueError("Por ahora N_TASKS debe ser 20 o 30")

    rows = list(BASE_TASK_ROWS)

    if n_tasks == 30:
        additional_profiles = BASE_TASK_ROWS[:10]

        for new_id, base_row in zip(range(21, 31), additional_profiles):
            _, visual, load, med, pers, t_opt, t_eff, t_ineff = base_row

            rows.append(
                (
                    new_id,
                    visual,
                    load,
                    med,
                    pers,
                    t_opt,
                    t_eff,
                    t_ineff,
                )
            )

    return rows


def build_tasks(task_rows):
    return {
        row[0]: {
            "visual": row[1],
            "load": row[2],
            "med": row[3],
            "pers": row[4],
            "t_opt": row[5],
            "t_eff": row[6],
            "t_ineff": row[7],
        }
        for row in task_rows
    }


def build_task_to_node(tasks, active_node_names):
    """
    Mantiene intacta la asignación original de las tareas 1-20.
    Si existen tareas adicionales, se asignan preferentemente
    a los nodos nuevos E, F y G.
    """

    demand_nodes = [
        name for name in active_node_names
        if name != "Base"
    ]

    task_ids = sorted(tasks.keys())
    task_to_node = {}

    # ========================================================
    # 1. Mantener asignación original para tareas 1-20
    # ========================================================

    for task_id in task_ids:
        if task_id in BASE_TASK_TO_NODE:
            node_name = BASE_TASK_TO_NODE[task_id]

            if node_name not in demand_nodes:
                raise ValueError(
                    f"La tarea base {task_id} está asignada a {node_name}, "
                    f"pero ese nodo no está activo."
                )

            task_to_node[task_id] = node_name

    # ========================================================
    # 2. Asignar tareas adicionales, si existen
    # ========================================================

    additional_task_ids = [
        task_id for task_id in task_ids
        if task_id not in BASE_TASK_TO_NODE
    ]

    # Si existen E, F y G activos, las tareas nuevas se asignan ahí.
    new_task_nodes = [
        node_name for node_name in ["E", "F", "G"]
        if node_name in demand_nodes
    ]

    # Si no están activos E-G, se asignan a los nodos de demanda disponibles.
    if len(new_task_nodes) == 0:
        new_task_nodes = demand_nodes

    for idx, task_id in enumerate(additional_task_ids):
        node_name = new_task_nodes[idx % len(new_task_nodes)]
        task_to_node[task_id] = node_name

    # Control de consistencia
    missing_tasks = sorted(set(task_ids) - set(task_to_node.keys()))

    if len(missing_tasks) > 0:
        raise ValueError(
            f"Hay tareas sin nodo asignado: {missing_tasks}"
        )

    return task_to_node

task_rows = build_task_rows(N_TASKS)
tasks = build_tasks(task_rows)

def classify_task_priority(task):
    if task["med"] > 0:
        return "medical"

    if task["pers"] > 0:
        return "personnel"

    if task["load"] > 0:
        return "cargo"

    raise ValueError(
        "La tarea no tiene una necesidad operacional definida."
    )


def raw_humanitarian_impact(task, task_class):
    """Resultado físico usado para definir q_i; no es un costo de recursos."""
    if task_class == "medical":
        return float(task["med"]), "medical evacuees"

    if task_class == "personnel":
        return float(task["pers"]), "people transported"

    if task_class == "cargo":
        return float(task["load"]), "kg delivered"

    raise ValueError(f"Clase de tarea desconocida: {task_class}")


for task in tasks.values():
    priority_class = classify_task_priority(task)
    raw_impact, impact_unit = raw_humanitarian_impact(
        task,
        priority_class,
    )
    impact_reference = float(
        IMPACT_REFERENCES[priority_class]
    )

    if impact_reference <= 0:
        raise ValueError(
            "Todas las referencias de impacto deben ser positivas."
        )

    task["priority_class"] = priority_class
    task["class_weight"] = (
        float(PRIORITY_WEIGHTS[priority_class])
        if USE_PRIORITY_WEIGHTS
        else 1.0
    )

    # Alias de compatibilidad: mantiene intactas tablas y diagnósticos
    # posteriores que ya utilizan la columna weight.
    task["weight"] = task["class_weight"]

    task["raw_impact"] = raw_impact
    task["impact_unit"] = impact_unit
    task["impact_reference"] = impact_reference
    task["impact"] = raw_impact / impact_reference
    task["potential_value"] = (
        task["class_weight"] * task["impact"]
    )

    if OBJECTIVE_MODE == 'multidimensional':
        components = [PRIORITY_WEIGHTS['medical']*task['med']/IMPACT_REFERENCES['medical'],
                      PRIORITY_WEIGHTS['personnel']*task['pers']/IMPACT_REFERENCES['personnel'],
                      PRIORITY_WEIGHTS['cargo']*task['load']/IMPACT_REFERENCES['cargo']]
        if not USE_PRIORITY_WEIGHTS:
            components = [task['med']/IMPACT_REFERENCES['medical'],
                          task['pers']/IMPACT_REFERENCES['personnel'],
                          task['load']/IMPACT_REFERENCES['cargo']]
        task['potential_value'] = float(sum(components))
        task['class_weight'] = sum(PRIORITY_WEIGHTS.values()) if USE_PRIORITY_WEIGHTS else 3.0
        task['weight'] = task['class_weight']
        task['impact'] = task['potential_value']/task['class_weight']

    if not (0 < task["impact"] <= 1):
        raise ValueError(
            "El impacto normalizado debe cumplir 0 < q_i <= 1."
        )


TOTAL_POTENTIAL_VALUE = sum(
    task["potential_value"]
    for task in tasks.values()
)

if TOTAL_POTENTIAL_VALUE <= 0:
    raise ValueError(
        "El valor potencial total de la misión debe ser positivo."
    )


task_to_node = build_task_to_node(
    tasks,
    ACTIVE_NODE_NAMES
)

print(
    "Total potential mission value:",
    TOTAL_POTENTIAL_VALUE,
)

# ============================================================
# Helicópteros
# ============================================================

FLEET_ROWS = [
    ("H1", "H125_light",        True,  300, 1, 2, 190),
    ("H2", "H125_light",        False, 300, 1, 2, 190),

    ("H3", "AS365_Dauphin",     True,  500, 2, 4, 210),
    ("H4", "AS365_Dauphin",     False, 500, 2, 4, 210),

    ("H5", "H215M_Cougar",      True,  900, 3, 8, 200),
    ("H6", "H215M_Cougar",      False, 900, 3, 8, 200),
]


def build_helicopters(n_helicopters):
    if n_helicopters < 1 or n_helicopters > len(FLEET_ROWS):
        raise ValueError(
            f"n_helicopters debe estar entre 1 y {len(FLEET_ROWS)}"
        )

    selected_rows = FLEET_ROWS[:n_helicopters]

    return {
        h: {
            "model": model,
            "visual": visual,
            "load": load,
            "med": med,
            "pers": pers,
            "speed": speed,
        }
        for h, model, visual, load, med, pers, speed in selected_rows
    }


helicopters = build_helicopters(N_HELICOPTERS)

# ============================================================
# Control de configuración
# ============================================================

print("=" * 70)
print("SCENARIO CONFIGURATION")
print("=" * 70)

print(f"Scenario name     : {SCENARIO_NAME}")
print(f"Demand nodes      : {N_DEMAND_NODES}")
print(f"Active nodes      : {ACTIVE_NODE_NAMES}")
print(f"Helicopters       : {N_HELICOPTERS}")
print(f"Tasks             : {N_TASKS}")
print(f"Figures directory : {FIGURES_DIR}")

print("\nTasks per node:")
task_distribution = (
    pd.Series(task_to_node)
    .value_counts()
    .sort_index()
)

display(task_distribution.to_frame("Number of tasks"))

print("\nTask-to-node assignment:")
display(
    pd.DataFrame({
        "Task ID": list(task_to_node.keys()),
        "Node": list(task_to_node.values())
    }).sort_values("Task ID")
)

print("\nFleet:")
display(pd.DataFrame(helicopters).T)
def haversine_distance_km(node_a, node_b):
    """
    Calcula la distancia geodésica aproximada entre dos nodos GPS
    usando la fórmula de Haversine.

    Las coordenadas deben estar en formato:
    (latitud, longitud)

    Retorna distancia en kilómetros.
    """

    lat1, lon1 = nodes[node_a]
    lat2, lon2 = nodes[node_b]

    radius_earth_km = 6371.0088

    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)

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
    

def travel_time_minutes(h, node_a, node_b):
    if node_a == node_b:
        return 0.0

    distance_km = haversine_distance_km(node_a, node_b)
    speed_kmh = helicopters[h]["speed"]

    return 60.0 * distance_km / speed_kmh


def logistic_core(t, t_eff):
    return 1.0 / (
        1.0 + math.exp(ALPHA * (t - t_eff))
    )


def satisfaction(t, task):
    t_opt = task["t_opt"]
    t_eff = task["t_eff"]
    t_ineff = task["t_ineff"]

    if not (t_opt < t_eff < t_ineff):
        raise ValueError(
            "Los umbrales deben cumplir "
            "t_opt < t_eff < t_ineff."
        )

    if t <= t_opt:
        return 1.0

    if t >= t_ineff:
        return 0.0

    logistic_t = logistic_core(t, t_eff)
    logistic_eff = 0.5

    if t <= t_eff:
        logistic_opt = logistic_core(
            t_opt,
            t_eff
        )

        value = (
            0.5
            + 0.5
            * (logistic_t - logistic_eff)
            / (logistic_opt - logistic_eff)
        )
    else:
        logistic_ineff = logistic_core(
            t_ineff,
            t_eff
        )

        value = (
            0.5
            * (logistic_t - logistic_ineff)
            / (logistic_eff - logistic_ineff)
        )

    return max(0.0, min(1.0, value))


def task_benefit(task_id, finish_time):
    task = tasks[task_id]

    return (
        task["potential_value"]
        * satisfaction(finish_time, task)
        / TOTAL_POTENTIAL_VALUE
    )


# Invariante de normalización: si todas las tareas terminan en t=0,
# el valor humanitario acumulado de la misión es exactamente 1.
assert np.isclose(
    sum(
        task_benefit(task_id, 0.0)
        for task_id in tasks
    ),
    1.0,
    atol=1e-12,
)

def ceil_steps(minutes, time_unit):
    return int(math.ceil((minutes - 1e-9) / time_unit))

def time_from_step(k, time_unit):
    return k * time_unit

def can_execute_task_by_resources(h, task_id, load, med, pers):
    helo = helicopters[h]
    task = tasks[task_id]

    if task["visual"] and not helo["visual"]:
        return False

    if load < task["load"]:
        return False

    if med < task["med"]:
        return False

    if pers < task["pers"]:
        return False

    return True


def helo_to_str(h):
    if isinstance(h, str):
        h = h.strip()
        if h.startswith("H"):
            return h
        return f"H{h}"
    return f"H{int(h)}"


def helo_to_int(h):
    if isinstance(h, str):
        h = h.strip()
        if h.startswith("H"):
            return int(h.replace("H", ""))
        return int(h)
    return int(h)
def ceil_steps(minutes, time_unit):
    return int(math.ceil((minutes - 1e-9) / time_unit))


def time_from_step(k, time_unit):
    return k * time_unit


def make_state(node, k, load, med, pers):
    return (node, int(k), int(load), int(med), int(pers))


def start_state(h):
    p = helicopters[h]
    return make_state("Base", 0, p["load"], p["med"], p["pers"])


def sink_state():
    return ("SINK", -1, 0, 0, 0)


def build_state_graph_for_helicopter(h, time_unit=TIME_UNIT):
    tmax_steps = int(round(TMAX / time_unit))

    s0 = start_state(h)
    sink = sink_state()

    states = set([s0])
    queue = deque([s0])
    arcs = []

    while queue:
        current_state = queue.popleft()

        node, k, load, med, pers = current_state
        current_time = time_from_step(k, time_unit)

        # -----------------------------
        # Arcos de tarea
        # -----------------------------
        for task_id in tasks:

            if not can_execute_task_by_resources(h, task_id, load, med, pers):
                continue

            task_node = task_to_node[task_id]

            flight = travel_time_minutes(h, node, task_node)
            duration = flight + SERVICE_TIME
            duration_steps = ceil_steps(duration, time_unit)

            k_new = k + duration_steps

            if k_new > tmax_steps:
                continue

            finish_time = time_from_step(k_new, time_unit)

            task = tasks[task_id]

            new_state = make_state(
                task_node,
                k_new,
                load - task["load"],
                med - task["med"],
                pers - task["pers"],
            )

            benefit = task_benefit(task_id, finish_time)

            # Evita crear arcos de tareas que ya no generan valor operacional.
            if benefit <= ZERO_BENEFIT_TOL:
                continue

            arcs.append({
                "h": h,
                "from": current_state,
                "to": new_state,
                "kind": "task",
                "task": task_id,
                "start_time": current_time,
                "finish_time": finish_time,
                "flight_time": flight,
                "service_time": SERVICE_TIME,
                "benefit": benefit,
                "satisfaction": satisfaction(finish_time,task),
                "priority_class": task["priority_class"],
                "task_weight": task["weight"],
            })

            if new_state not in states:
                states.add(new_state)
                queue.append(new_state)

        # -----------------------------
        # Arco de retorno a base
        # -----------------------------
        if node != "Base":
            flight = travel_time_minutes(h, node, "Base")
            duration = flight + RECOVERY_TIME
            duration_steps = ceil_steps(duration, time_unit)

            k_new = k + duration_steps

            if k_new <= tmax_steps:
                p = helicopters[h]

                new_state = make_state(
                    "Base",
                    k_new,
                    p["load"],
                    p["med"],
                    p["pers"],
                )

                arcs.append({
                    "h": h,
                    "from": current_state,
                    "to": new_state,
                    "kind": "return",
                    "task": None,
                    "start_time": current_time,
                    "finish_time": time_from_step(k_new, time_unit),
                    "flight_time": flight,
                    "service_time": RECOVERY_TIME,
                    "benefit": 0.0,
                    "satisfaction": None,
                    "priority_class": None,
                    "task_weight": None,
                })

                if new_state not in states:
                    states.add(new_state)
                    queue.append(new_state)

    # -----------------------------
    # Arcos de término
    # -----------------------------
    states.add(sink)

    for s in list(states):
        if s == sink:
            continue

        node, k, load, med, pers = s

        if node != "Base":
            continue

        arcs.append({
            "h": h,
            "from": s,
            "to": sink,
            "kind": "end",
            "task": None,
            "start_time": time_from_step(k, time_unit),
            "finish_time": time_from_step(k, time_unit),
            "flight_time": 0.0,
            "service_time": 0.0,
            "benefit": 0.0,
            "satisfaction": None,
            "priority_class": None,
            "task_weight": None,
        })

    return list(states), arcs


def build_full_exact_graph(time_unit=TIME_UNIT):
    states_by_h = {}
    arcs_by_h = {}
    all_arcs = []

    print("\nConstruyendo red de estados exacta...\n")

    for h in helicopters:
        states, arcs = build_state_graph_for_helicopter(h, time_unit)

        states_by_h[h] = states
        arcs_by_h[h] = arcs
        all_arcs.extend(arcs)

        print(f"{h}: {len(states):,} estados | {len(arcs):,} arcos")

    print(f"\nTotal arcos/variables binarias: {len(all_arcs):,}")

    return states_by_h, arcs_by_h, all_arcs


def build_exact_milp_matrices(states_by_h, arcs_by_h, all_arcs):
    n_vars = len(all_arcs)

    c = np.array([-arc["benefit"] for arc in all_arcs], dtype=float)

    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)
    integrality = np.ones(n_vars, dtype=int)

    row_idx = []
    col_idx = []
    vals = []

    rhs_lb = []
    rhs_ub = []

    current_row = 0

    arc_global_index = {}
    offset = 0

    for h in helicopters:
        for local_idx, arc in enumerate(arcs_by_h[h]):
            arc_global_index[(h, local_idx)] = offset + local_idx
        offset += len(arcs_by_h[h])

    # -----------------------------
    # Conservación de flujo
    # -----------------------------
    for h in helicopters:
        outgoing = defaultdict(list)
        incoming = defaultdict(list)

        for local_idx, arc in enumerate(arcs_by_h[h]):
            j = arc_global_index[(h, local_idx)]
            outgoing[arc["from"]].append(j)
            incoming[arc["to"]].append(j)

        s0 = start_state(h)
        sink = sink_state()

        for state in states_by_h[h]:
            for j in outgoing.get(state, []):
                row_idx.append(current_row)
                col_idx.append(j)
                vals.append(1.0)

            for j in incoming.get(state, []):
                row_idx.append(current_row)
                col_idx.append(j)
                vals.append(-1.0)

            if state == s0:
                rhs = 1.0
            elif state == sink:
                rhs = -1.0
            else:
                rhs = 0.0

            rhs_lb.append(rhs)
            rhs_ub.append(rhs)
            current_row += 1

    # -----------------------------
    # Cada tarea máximo una vez
    # -----------------------------
    for task_id in tasks:
        for j, arc in enumerate(all_arcs):
            if arc["kind"] == "task" and arc["task"] == task_id:
                row_idx.append(current_row)
                col_idx.append(j)
                vals.append(1.0)

        rhs_lb.append(-np.inf)
        rhs_ub.append(1.0)
        current_row += 1

    A = coo_matrix(
        (vals, (row_idx, col_idx)),
        shape=(current_row, n_vars)
    ).tocsr()

    constraints = LinearConstraint(
        A,
        np.array(rhs_lb, dtype=float),
        np.array(rhs_ub, dtype=float)
    )

    bounds = Bounds(lb, ub)

    return c, integrality, bounds, constraints, A


def solve_exact_ttap_v01(time_unit=TIME_UNIT, time_limit=180, mip_rel_gap=1e-6, verbose=True):
    t0 = time.time()

    states_by_h, arcs_by_h, all_arcs = build_full_exact_graph(time_unit)

    c, integrality, bounds, constraints, A = build_exact_milp_matrices(
        states_by_h,
        arcs_by_h,
        all_arcs
    )

    print("\nResolviendo MILP exacto...\n")
    print(f"Variables binarias : {len(all_arcs):,}")
    print(f"Restricciones      : {A.shape[0]:,}")
    print(f"No ceros matriz A  : {A.nnz:,}")
    print(f"Time limit         : {time_limit} segundos")
    print(f"MIP relative gap   : {mip_rel_gap}")

    solver_started = time.perf_counter()
    result = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={
            "time_limit": time_limit,
            "mip_rel_gap": mip_rel_gap,
            "disp": verbose,
        }
    )

    solver_seconds = time.perf_counter() - solver_started
    runtime = time.time() - t0

    has_incumbent = result.x is not None
    objective_value = -float(result.fun) if has_incumbent else np.nan
    mip_gap = getattr(result, 'mip_gap', np.nan)
    if has_incumbent:
        activity = A @ result.x
        assert np.all(np.abs(result.x-np.rint(result.x)) <= 1e-5)
        assert np.all(result.x >= -1e-6) and np.all(result.x <= 1+1e-6)
        assert np.all(activity >= constraints.lb-1e-5)
        assert np.all(activity <= constraints.ub+1e-5)

    summary = {
        "method": "Exact-HiGHS" if result.success else "HiGHS incumbent" if has_incumbent else "HiGHS (no incumbent)",
        "benefit": objective_value,
        "completed_tasks": None,
        "uncompleted_tasks": None,
        "runtime_sec": runtime,
        "optimal": bool(result.success),
        "has_incumbent": has_incumbent,
        "solver_sec": solver_seconds,
        "objective_mode": OBJECTIVE_MODE,
        "solver_message": result.message,
        "mip_gap": mip_gap,
        "variables": len(all_arcs),
        "constraints": A.shape[0],
        "nonzeros": A.nnz,
    }

    print("\n============================================================")
    print("EXACT RESULTS")
    print("============================================================")
    print(f"Solver status      : {result.message}")
    print(f"Beneficio total    : {objective_value:.6f}")
    print(f"Runtime            : {runtime:.6f} sec")
    print(f"Óptimo certificado : {result.success}")

    return result, all_arcs, states_by_h, arcs_by_h, summary


def decode_exact_solution(result, all_arcs):
    selected_indices = [
        j for j, value in enumerate(result.x)
        if value > 0.5
    ]

    selected_arcs = [all_arcs[j] for j in selected_indices]

    selected_by_h = defaultdict(list)

    for arc in selected_arcs:
        selected_by_h[arc["h"]].append(arc)

    rows = []

    for h in helicopters:
        out_arc = {
            arc["from"]: arc
            for arc in selected_by_h[h]
        }

        current = start_state(h)

        while True:
            arc = out_arc.get(current)

            if arc is None:
                break

            if arc["kind"] == "end":
                break

            if arc["kind"] == "task":
                task_id = arc["task"]
                next_state = arc["to"]

                rows.append({
                    "Method": "Exact-HiGHS",
                    "Helo ID": helo_to_int(h),
                    "Task ID": task_id,
                    "Node": task_to_node[task_id],
                    "Start Node": current[0],
                    "Start Time": arc["start_time"],
                    "Flight Time": arc["flight_time"],
                    "Service Time": arc["service_time"],
                    "Total Task Time": arc["flight_time"] + arc["service_time"],
                    "Completion Time": arc["finish_time"],
                    "Benefit": arc["benefit"],
                    "Remaining Load": next_state[2],
                    "Remaining Medical": next_state[3],
                    "Remaining Personnel": next_state[4],
                    "Status": "Task Executed",
                    "Priority Class": arc["priority_class"],
                    "Task Weight": arc["task_weight"],
                    "Temporal Satisfaction": arc["satisfaction"],
                })

            elif arc["kind"] == "return":
                next_state = arc["to"]

                rows.append({
                    "Method": "Exact-HiGHS",
                    "Helo ID": helo_to_int(h),
                    "Task ID": "Idle",
                    "Node": "Base",
                    "Start Node": current[0],
                    "Start Time": arc["start_time"],
                    "Flight Time": arc["flight_time"],
                    "Service Time": arc["service_time"],
                    "Total Task Time": arc["flight_time"] + arc["service_time"],
                    "Completion Time": arc["finish_time"],
                    "Benefit": 0.0,
                    "Remaining Load": next_state[2],
                    "Remaining Medical": next_state[3],
                    "Remaining Personnel": next_state[4],
                    "Status": "Idle",
                    "Priority Class": arc["priority_class"],
                    "Task Weight": arc["task_weight"],
                    "Temporal Satisfaction": arc["satisfaction"],
                })

            current = arc["to"]

    df = pd.DataFrame(rows)

    if not df.empty:
        df = df.sort_values(
            by=["Completion Time", "Helo ID"]
        ).reset_index(drop=True)

    return df



