import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.sparse import csr_matrix
import os
import time
import re
import glob

# -----------------------------------------------------------
# CONFIGURATION & DYNAMIC PATHS
# -----------------------------------------------------------

# Automatically find the absolute path of the directory this script is in
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level to find the data folder and set the output file
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "ml1m_sparse_versions_filtered")
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "results_itemcf.csv")

K_NEIGHBORS = 40

# -----------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------

def parse_filename(filename):
    """Parses the filename to extract keep_version, keep_ratio, and seed."""
    match = re.search(r'ml1m_(keep_(\d+))_seed(\d+)_filtered\.csv', filename)
    if match:
        keep_version = match.group(1)
        keep_percent = int(match.group(2))
        seed = int(match.group(3))
        keep_ratio = keep_percent / 100.0
        return keep_version, keep_ratio, seed
    return "unknown", 1.0, 0

def get_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# -----------------------------------------------------------
# ITEM-BASED COLLABORATIVE FILTERING LOGIC
# -----------------------------------------------------------

def process_dataset(file_path):
    filename = os.path.basename(file_path)
    print(f"\nProcessing {filename}...")
    keep_version, keep_ratio, seed = parse_filename(filename)
    
    # ============================
    # 1. Load CSV
    # ============================
    df = pd.read_csv(file_path)
    
    # ============================
    # 2. Train-test split (80/20)
    # ============================
    try:
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['user_id'], random_state=42)
    except ValueError:
        # Fallback if stratification fails due to extremely sparse data (users with only 1 rating)
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # ============================
    # 3. Train (Compute Item Similarity)
    # ============================
    start_time = time.time()
    
    # Create User-Item Matrix and transpose it so Items are rows (for Item-CF)
    train_matrix_df = train_df.pivot_table(index='user_id', columns='item_id', values='rating').fillna(0)
    item_matrix = train_matrix_df.T
    
    # Compute Cosine Similarity between items
    similarity_matrix = cosine_similarity(item_matrix)
    item_similarity_df = pd.DataFrame(similarity_matrix, index=item_matrix.index, columns=item_matrix.index)
    
    train_time = time.time() - start_time
    
    # Calculate means for fallbacks
    user_means = train_df.groupby('user_id')['rating'].mean()
    global_mean = train_df['rating'].mean()

    # ============================
    # 4. Predict & Evaluate
    # ============================
    print("Predicting on test set...")
    y_true = []
    y_pred = []
    
    # Optimization: Pre-fetch data structures for speed
    test_data = test_df[['user_id', 'item_id', 'rating']].values
    sim_values = item_similarity_df.values
    item_index_map = {item: i for i, item in enumerate(item_similarity_df.index)}
    
    train_matrix_sparse = csr_matrix(train_matrix_df.values)
    user_index_map = {user: i for i, user in enumerate(train_matrix_df.index)}

    for row in test_data:
        u_id, i_id, r_true = row[0], row[1], row[2]
        y_true.append(r_true)
        
        pred = global_mean
        
        # Check if the user exists in our training data
        if u_id in user_index_map:
            u_idx = user_index_map[u_id]
            u_row = train_matrix_sparse.getrow(u_idx)
            u_indices = u_row.indices
            u_data = u_row.data
            
            # Check if the item exists in our training data
            if i_id in item_index_map:
                i_sim_idx = item_index_map[i_id]
                relevant_sims = sim_values[i_sim_idx, u_indices]
                
                candidates = []
                for sim, rating in zip(relevant_sims, u_data):
                    candidates.append((sim, rating))
                
                # Sort by highest similarity
                candidates.sort(key=lambda x: x[0], reverse=True)
                top_k_candidates = candidates[:K_NEIGHBORS]
                
                w_sum = 0
                w_total = 0
                for sim, rating in top_k_candidates:
                    w_sum += sim * rating
                    w_total += abs(sim)
                
                if w_total > 0:
                    pred = w_sum / w_total
                else:
                    pred = user_means.get(u_id, global_mean)
            else:
                pred = user_means.get(u_id, global_mean)
        
        # Clip predictions to 1-5 star scale
        pred = max(1.0, min(5.0, pred))
        y_pred.append(pred)

    rmse = get_rmse(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    # ============================
    # 5. Return Data Row
    # ============================
    return {
        'method': 'itemcf',
        'keep_version': keep_version,
        'keep_ratio': f"{keep_ratio:.2f}",
        'seed': seed,
        'rmse': round(rmse, 4),
        'mae': round(mae, 4),
        'train_time_sec': round(train_time, 4)
    }

# -----------------------------------------------------------
# MAIN EXECUTION
# -----------------------------------------------------------

def main():
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory not found at {DATA_DIR}")
        print("Please ensure the 'ml1m_sparse_versions_filtered' folder is located one level above this script.")
        return

    all_csv_files = glob.glob(os.path.join(DATA_DIR, "*filtered*.csv"))
    all_csv_files.sort()
    
    print(f"Found {len(all_csv_files)} sparse datasets.")
    
    results = []
    
    for file_path in all_csv_files:
        res = process_dataset(file_path)
        if res:
            results.append(res)
            print(f"Result -> RMSE: {res['rmse']}, Time: {res['train_time_sec']}s")

    # Save to CSV
    results_df = pd.DataFrame(results)
    cols = ['method', 'keep_version', 'keep_ratio', 'seed', 'rmse', 'mae', 'train_time_sec']
    results_df = results_df[cols]
    results_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nAll done! Results successfully saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()