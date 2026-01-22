from scipy.spatial.distance import cdist
import pickle
import numpy as np
import pandas as pd

def detect_anomalies(new_data, model_path="models/anomaly_pipeline.pkl"):
    """
    Detect anomalies on new/test data using pre-saved scaler, PCA, and cluster centers.
    Returns a DataFrame with engine_id, cycle, and anomaly_score.
    """
    try:
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file not found at {model_path}. Please ensure the model is trained and saved first.")
    except Exception as e:
        raise Exception(f"Error loading model: {str(e)}")

    scaler = pipeline["scaler"]
    pca = pipeline["pca"]
    dbscan = pipeline["dbscan"]
    window_size = pipeline["window_size"]
    
    if new_data is None or new_data.empty:
        raise ValueError("Input data is empty or None")
    
    required_cols = ["unit", "cycle"]
    missing_cols = [col for col in required_cols if col not in new_data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    feature_cols = [c for c in new_data.columns if c.startswith("op") or c.startswith("s")]
    if not feature_cols:
        raise ValueError("No feature columns found (columns starting with 'op' or 's')")

    X_windows, engine_ids, cycle_nums = [], [], []
    for unit, g in new_data.groupby("unit"):
        g_sorted = g.sort_values("cycle")
        data = g_sorted[feature_cols].values
        for i in range(len(data) - window_size + 1):
            X_windows.append(data[i:i+window_size])
            engine_ids.append(unit)
            cycle_nums.append(g_sorted["cycle"].values[i+window_size-1])

    X_windows = np.array(X_windows)
    engine_ids = np.array(engine_ids)
    cycle_nums = np.array(cycle_nums)

    X_flat = X_windows.reshape(X_windows.shape[0], -1)

    X_scaled = scaler.transform(X_flat)
    X_pca = pca.transform(X_scaled)

    X_reconstructed = pca.inverse_transform(X_pca)
    X_original_scaled = scaler.inverse_transform(X_flat)
    reconstruction_errors = np.mean((X_original_scaled - X_reconstructed) ** 2, axis=1)

    min_error = reconstruction_errors.min()
    max_error = reconstruction_errors.max()
    if max_error > min_error:
        anomaly_scores = (reconstruction_errors - min_error) / (max_error - min_error)
    else:
        anomaly_scores = np.zeros_like(reconstruction_errors)

    anomalies_df = pd.DataFrame({
        "engine_id": engine_ids,
        "cycle": cycle_nums,
        "anomaly_score": anomaly_scores
    })
    anomalies_df.sort_values(by="anomaly_score", ascending=False, inplace=True)
    anomalies_df.reset_index(drop=True, inplace=True)

    return anomalies_df