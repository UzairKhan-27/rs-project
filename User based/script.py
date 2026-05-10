import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
import time
import os
import glob
import re

# -----------------------------------------------------------
# CONFIGURATION & DYNAMIC PATHS
# -----------------------------------------------------------

# Automatically find the absolute path of the directory this script is in
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level to find the data folder and set the output file
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "ml1m_sparse_versions_filtered")
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "results_usercf.csv")

# -----------------------------------------------------------
# USER-BASED COLLABORATIVE FILTERING (COSINE, k=40)
# -----------------------------------------------------------

def user_based_cf(csv_path, k=40):
    print(f"\nProcessing file: {os.path.basename(csv_path)}")

    # ============================
    # 1. Load dataset
    # ============================
    df = pd.read_csv(csv_path)

    # Extract metadata from filename safely using regex (better for edge cases)
    file_name = os.path.basename(csv_path)
    match = re.search(r'ml1m_(keep_(\d+))_seed(\d+)_filtered\.csv', file_name)
    if match:
        keep_version = match.group(1)
        keep_ratio = int(match.group(2)) / 100.0
        seed = int(match.group(3))
    else:
        keep_version = "unknown"
        keep_ratio = 1.0
        seed = 0

    # ============================
    # 2. Train-test split (80/20)
    # ============================
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42
    )

    # ============================
    # 3. Create user-item matrix
    # ============================
    user_item = train_df.pivot_table(
        index="user_id",
        columns="item_id",
        values="rating"
    )

    # Fill NaN with 0 for similarity computation
    user_item_filled = user_item.fillna(0)

    # ============================
    # 4. Compute cosine similarity
    # ============================
    print("Computing cosine similarity...")

    t0 = time.time()

    similarity_matrix = cosine_similarity(user_item_filled)
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=user_item.index,
        columns=user_item.index
    )

    train_time_sec = time.time() - t0

    # ============================
    # 5. Prediction function
    # ============================
    def predict_rating(user, item):

        # Fallback for unknown user/item
        if user not in similarity_df.index or item not in user_item.columns:
            return train_df["rating"].mean()

        neighbors = user_item[item].dropna().index

        if len(neighbors) == 0:
            return train_df["rating"].mean()

        similarities = similarity_df.loc[user, neighbors]

        # Select top-k neighbors
        top_k_sims = similarities.nlargest(k)

        neighbor_ratings = user_item.loc[top_k_sims.index, item]

        if top_k_sims.sum() == 0:
            return train_df["rating"].mean()

        prediction = np.dot(top_k_sims.values, neighbor_ratings.values) / top_k_sims.sum()
        return prediction

    # ============================
    # 6. Predict on test set
    # ============================
    print("Predicting on test set...")

    predictions = []
    actuals = []

    for _, row in test_df.iterrows():
        user = row["user_id"]
        item = row["item_id"]

        predictions.append(predict_rating(user, item))
        actuals.append(row["rating"])

    # Old sklearn may not support squared=False
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)

    # ============================
    # 7. Return one row for results CSV
    # ============================
    return {
        "method": "usercf",
        "keep_version": keep_version,
        "keep_ratio": keep_ratio,  # numeric
        "seed": seed,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "train_time_sec": round(train_time_sec, 4)
    }

# -----------------------------------------------------------
# MAIN EXECUTION — RUN THROUGH ALL FILES
# -----------------------------------------------------------

if __name__ == "__main__":

    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory not found at {DATA_DIR}")
        print("Please ensure the 'ml1m_sparse_versions_filtered' folder is located one level above this script.")
        exit()

    all_csv_files = glob.glob(os.path.join(DATA_DIR, "*filtered*.csv"))
    all_csv_files.sort()

    print("Found files:", len(all_csv_files))

    all_results = []

    for path in all_csv_files:
        row = user_based_cf(path)
        all_results.append(row)
        print(f"Result -> RMSE: {row['rmse']}, Time: {row['train_time_sec']}s")

    results_df = pd.DataFrame(all_results)
    
    # Ensure column order
    cols = ['method', 'keep_version', 'keep_ratio', 'seed', 'rmse', 'mae', 'train_time_sec']
    results_df = results_df[cols]
    
    results_df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nAll done! Results saved to {OUTPUT_FILE}")