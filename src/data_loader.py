import json
from pathlib import Path
import numpy as np

def load_data(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    stores = data["stores"]
    return {
        "variant": data["variant"], "seed": data["seed"], "budget": float(data["budget"]),
        "ids": np.array([s["id"] for s in stores], dtype=int),
        "demand": np.array([s["demand"] for s in stores], dtype=float),
        "revenue": np.array([s["revenue_per_unit"] for s in stores], dtype=float),
        "capacity": np.array([s["capacity"] for s in stores], dtype=float),
        "closure_cost": np.array([s["closure_cost"] for s in stores], dtype=float),
        "eligible": np.array(data["eligible"], dtype=int),
        "units": data["units"]
    }

def generate_scale_data(n, seed):
    """Deterministic data for the required 10/20/40-point scale experiment."""
    rng = np.random.default_rng(seed + n)
    demand = rng.integers(85, 135, size=n).astype(float)
    revenue = np.round(rng.uniform(8.8, 12.5, size=n), 2)
    capacity = np.round(demand * rng.uniform(0.96, 1.08, size=n), 2)
    closure_cost = rng.integers(75, 135, size=n).astype(float)
    # Each demand point can use itself and its immediate neighbors.
    eligible = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in (i-1, i, i+1):
            if 0 <= j < n:
                eligible[i, j] = 1
    budget = float(0.42 * closure_cost.sum())
    return {"ids": np.arange(1, n+1), "demand": demand, "revenue": revenue,
            "capacity": capacity, "closure_cost": closure_cost, "eligible": eligible,
            "budget": budget}
