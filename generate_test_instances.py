"""
Generate test instances for all 9 problem sizes.
All parameters match training distribution.
Saves to TEST_INSTANCE/ folder as Excel files.
"""
import os
import random
import json
import numpy as np
import pandas as pd

SEED = 42
N_INSTANCES = 50
OUTPUT_DIR = "./TEST_INSTANCE"

SIZES = [
    # (num_weapons, num_targets, max_time, label)
    (5, 5, 5, "5M_5N_5T"),
    (5, 7, 5, "5M_7N_5T"),
    (7, 5, 5, "7M_5N_5T"),
    (15, 15, 5, "15M_15N_5T"),
    (15, 20, 5, "15M_20N_5T"),
    (20, 20, 5, "20M_20N_5T"),
    (30, 30, 5, "30M_30N_5T"),
    (30, 30, 10, "30M_30N_10T"),
    (50, 50, 10, "50M_50N_10T"),
]

# Ranges (same as training)
VALUE_RANGE = (1, 10)
PROB_RANGE = (0.2, 0.9)
AMM_RANGE = (1, 3)
PREP_RANGE = (1, 2)
COST_VALUES = [20, 30, 40, 50, 60, 70, 80, 90, 100]


def generate_instances(nw, nt, mt, n, rng):
    instances = []
    for _ in range(n):
        V = [rng.randint(VALUE_RANGE[0], VALUE_RANGE[1]) for _ in range(nt)]
        P = np.round(
            np.array([[rng.uniform(PROB_RANGE[0], PROB_RANGE[1]) for _ in range(nt)] for _ in range(nw)]),
            4
        )
        max_start = max(0, mt // 2)
        TW = [(rng.randint(0, max_start), mt) for _ in range(nt)]
        AMM = [rng.randint(AMM_RANGE[0], AMM_RANGE[1]) for _ in range(nw)]
        PREP = [rng.randint(PREP_RANGE[0], PREP_RANGE[1]) for _ in range(nw)]
        COST = [rng.choice(COST_VALUES) for _ in range(nw)]

        instances.append({
            'M': nw,
            'N': nt,
            'T': mt,
            'V': json.dumps(V),
            'P': json.dumps(P.tolist()),
            'TW': json.dumps(TW),
            'AMM': json.dumps(AMM),
            'PREP': json.dumps(PREP),
            'COST': json.dumps(COST),
        })
    return instances


def main():
    rng = random.Random(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for nw, nt, mt, label in SIZES:
        instances = generate_instances(nw, nt, mt, N_INSTANCES, rng)
        df = pd.DataFrame(instances)
        path = os.path.join(OUTPUT_DIR, f"{label}.xlsx")
        df.to_excel(path, index=False)
        print(f"Saved {len(instances)} instances to {path}")

    print(f"\nDone. {len(SIZES)} files, {N_INSTANCES} instances each, seed={SEED}")


if __name__ == "__main__":
    main()
