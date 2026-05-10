import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import glob
import time

# -----------------------------------------------------------
# CONFIGURATION & DYNAMIC PATHS
# -----------------------------------------------------------

# Automatically find the absolute path of the directory this script is in
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level to find the data folder
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "ml1m_sparse_versions_filtered")

# Save the results directly next to this script
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "mf_results.csv")

# -----------------------------------------------------------
# BIASED MATRIX FACTORIZATION (SGD)
# -----------------------------------------------------------

class BiasedMF:
    def __init__(self, n_factors=20, lr=0.005, reg=0.02, epochs=20):
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs

    def fit(self, train_df, n_users, n_items):
        # 1. Initialize Biases and Latent Factors
        self.global_mean = train_df['rating'].mean()
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)
        
        # Randomly initialize latent vectors between 0 and 0.1 (matching C++)
        self.P = np.random.normal(0.0, 0.1, (n_users, self.n_factors))
        self.Q = np.random.normal(0.0, 0.1, (n_items, self.n_factors))

        # Convert Pandas columns to NumPy arrays for faster iteration
        users = train_df['user_idx'].values
        items = train_df['item_idx'].values
        ratings = train_df['rating'].values

        # 2. Stochastic Gradient Descent Loop
        for epoch in range(self.epochs):
            # Shuffle data for each epoch
            indices = np.arange(len(ratings))
            np.random.shuffle(indices)

            for idx in indices:
                u = users[idx]
                i = items[idx]
                r = ratings[idx]

                # Predict
                pred = self.global_mean + self.b_u[u] + self.b_i[i] + np.dot(self.P[u], self.Q[i])

                # Calculate Error
                error = r - pred

                # Update Biases
                self.b_u[u] += self.lr * (error - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (error - self.reg * self.b_i[i])

                # Update Latent Factors
                P_u = self.P[u].copy()
                Q_i = self.Q[i].copy()

                self.P[u] += self.lr * (error * Q_i - self.reg * P_u)
                self.Q[i] += self.lr * (error * P_u - self.reg * Q_i)

    def predict(self, u, i):
        # Fallback if a user/item in the test set didn't exist in the training set
        if u >= len(self.b_u) or i >= len(self.b_i):
            return self.global_mean

        pred = self.global_mean + self.b_u[u] + self.b_i[i] + np.dot(self.P[u], self.Q[i])
        
        # Clip predictions to standard 1 to 5 star scale
        return np.clip(pred, 1.0, 5.0)

# -----------------------------------------------------------
# PROCESS AND EVALUATE
# -----------------------------------------------------------

def process_mf(csv_path):
    print(f"\nProcessing file: {os.path.basename(csv_path)}")

    # ============================
    # 1. Parse metadata
    # ============================
    file_name = os.path.basename(csv_path)
    parts = file_name.replace(".csv", "").split("_")
    
    try:
        keep_version = parts[1] + "_" + parts[2]
        keep_ratio = int(parts[2]) / 100.0
        seed = int(parts[3].replace("seed", ""))
    except Exception:
        keep_version = "unknown"
        keep_ratio = 1.0
        seed = 0

    # ============================
    # 2. Load dataset & Map IDs
    # ============================
    df = pd.read_csv(csv_path)

    # Creating contiguous indices (0 to N) for matrix arrays (Mimics C++ unordered_map)
    user_mapping = {u_id: idx for idx, u_id in enumerate(df['user_id'].unique())}
    item_mapping = {i_id: idx for idx, i_id in enumerate(df['item_id'].unique())}

    df['user_idx'] = df['user_id'].map(user_mapping)
    df['item_idx'] = df['item_id'].map(item_mapping)
    
    n_users = len(user_mapping)
    n_items = len(item_mapping)

    # ============================
    # 3. Train-test split (80/20)
    # ============================
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # ============================
    # 4. Train Model
    # ============================
    print("Training Biased MF...")
    t0 = time.time()
    
    # Matches the hyperparameters from mf.cpp
    model = BiasedMF(n_factors=20, lr=0.005, reg=0.02, epochs=20)
    model.fit(train_df, n_users, n_items)
    
    train_time_sec = time.time() - t0

    # ============================
    # 5. Predict on test set
    # ============================
    print("Predicting on test set...")
    predictions = []
    actuals = []

    for _, row in test_df.iterrows():
        # Handle cases where user/item wasn't seen in training map
        u_idx = row['user_idx'] if not pd.isna(row['user_idx']) else n_users + 1
        i_idx = row['item_idx'] if not pd.isna(row['item_idx']) else n_items + 1
        
        pred = model.predict(int(u_idx), int(i_idx))
        predictions.append(pred)
        actuals.append(row['rating'])

    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)

    # ============================
    # 6. Return Data Row
    # ============================
    return {
        "method": "biased_mf",
        "keep_version": keep_version,
        "keep_ratio": f"{keep_ratio:.2f}",
        "seed": seed,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "train_time_sec": round(train_time_sec, 4)
    }

# -----------------------------------------------------------
# MAIN EXECUTION — RUN THROUGH FILES
# -----------------------------------------------------------

if __name__ == "__main__":
    
    # Check if the folder exists first
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory not found at {DATA_DIR}")
        print("Please ensure the 'ml1m_sparse_versions_filtered' folder is located one level above this script.")
        exit()
    
    all_csv_files = glob.glob(os.path.join(DATA_DIR, "*filtered*.csv"))
    all_csv_files.sort()

    print("Found files:", len(all_csv_files))

    all_results = []
    for path in all_csv_files:
        row = process_mf(path)
        all_results.append(row)
        print(f"Finished {os.path.basename(path)}: RMSE={row['rmse']}, Time={row['train_time_sec']}s")

    # Save to CSV using the exact formatting required
    results_df = pd.DataFrame(all_results)
    cols = ['method', 'keep_version', 'keep_ratio', 'seed', 'rmse', 'mae', 'train_time_sec']
    results_df = results_df[cols]
    
    results_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nAll done! Results saved to {OUTPUT_FILE}")