from pathlib import Path
import runpy
ROOT = Path(__file__).resolve().parent
SOURCE_COMMIT = "07dd90042822e2cab84209fe81c9f31ecfe230a8"
OBJECTIVE_VERSION = "primary-output_matched-v3_fixed-references-3-3-500"
TOL = 1e-6


def load_kernel(experiment):
    """Load definitions only, and give every generated MILP a stable order."""
    ns = runpy.run_path(str(ROOT / f"frozen_generator_{experiment}.py"))
    path = ROOT / "frozen_ttap_core.py"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    original_builder = ns["build_state_graph_for_helicopter"]

    def stable_builder(scenario, helicopter):
        states, arcs = original_builder(scenario, helicopter)
        states.sort(key=repr)
        arcs.sort(key=lambda a: (repr(a["from"]), a["kind"],
                                 -1 if a["task"] is None else int(a["task"]),
                                 repr(a["to"])))
        return states, arcs

    ns["build_state_graph_for_helicopter"] = stable_builder
    return ns


