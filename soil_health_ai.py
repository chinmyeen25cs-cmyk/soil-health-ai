"""
=============================================================================
Soil Health AI System
=============================================================================
A comprehensive Python-based AI system for soil health analysis across
agricultural regions.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

RNG_SEED = 42
np.random.seed(RNG_SEED)

REGIONS = [
    "Region_A", "Region_B", "Region_C", "Region_D", "Region_E",
    "Region_F", "Region_G", "Region_H",
]
N_MONTHS  = 36
FEATURE_COLS = [
    "nitrogen", "phosphorus", "potassium",
    "moisture_levels", "pesticide_use", "fertilizer_use",
    "crop_rotation_index", "biodiversity_score",
]

def simulate_dataset():
    records = []
    region_baselines = {r: {
        "nitrogen":           np.random.uniform(30, 80),
        "phosphorus":         np.random.uniform(10, 50),
        "potassium":          np.random.uniform(50, 200),
        "moisture_levels":    np.random.uniform(25, 65),
        "pesticide_use":      np.random.uniform(0, 5),
        "fertilizer_use":     np.random.uniform(50, 200),
        "crop_rotation_index":np.random.uniform(0.3, 1.0),
        "biodiversity_score": np.random.uniform(20, 80),
    } for r in REGIONS}
    for region in REGIONS:
        base = region_baselines[region]
        degradation_trend = np.random.choice([True, False], p=[0.4, 0.6])
        trend_slope = np.random.uniform(0.2, 0.8) if degradation_trend else 0.0
        for month in range(N_MONTHS):
            noise = lambda scale: np.random.normal(0, scale)
            nitrogen = np.clip(base["nitrogen"] - trend_slope * month * 0.3 + noise(5), 0, 120)
            shs = (0.2 * nitrogen / 120 + 0.1 * base["phosphorus"] / 80) * 100
            records.append({"region": region, "month": month+1, "nitrogen": nitrogen, "soil_health_score": shs})
    return pd.DataFrame(records)

def main():
    df = simulate_dataset()
    df.to_csv(os.path.join(OUTPUT_DIR, "soil_health_dataset.csv"), index=False)

if __name__ == "__main__":
    main()