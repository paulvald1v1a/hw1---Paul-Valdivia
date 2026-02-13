import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler


def restore_standard_scaler(scaler_path: Path) -> StandardScaler:
    # Step 1: import necessary libraries (done at top of this module)

    # Step 2: Load a standardScaler object from the json file
    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler_data = json.load(f)
    scaler = StandardScaler(
        with_mean=scaler_data["with_mean"],
        with_std=scaler_data["with_std"],
    )
    # Restore learned parameters from the data dictionary
    scaler.mean_ = np.array(scaler_data["mean"]) # mean: mean of the distribution
    scaler.scale_ = np.array(scaler_data["scale"]) # scale: standard deviation of the distribution
    scaler.var_ = np.array(scaler_data["var"]) # var: variance of the distribution
    scaler.n_features_in_ = scaler_data["n_features"] # n_features: number of features in the dataset
    scaler.feature_names_in_ = np.array(scaler_data["feature_names"]) # feature_names: names of the features in the dataset

    # Done with restoring the StandardScaler object. It's now ready to use...
    return scaler
