import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------------------------------------
# CONFIGURATION & EXACT FOLDER MAPPING
# -----------------------------------------------------------
# SCRIPT_DIR is the main RS-PROJECT-MAIN folder since plot_results.py is there
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Map directly to the files inside your subfolders
USER_CF_FILE = os.path.join(SCRIPT_DIR, "User based", "results_usercf.csv")
ITEM_CF_FILE = os.path.join(SCRIPT_DIR, "Item Based", "results_itemcf.csv")
MF_FILE = os.path.join(SCRIPT_DIR, "Biased MF", "mf_results.csv")

# Folders for Long Tail data and saving graphs
ITEM_COUNT_DIR = os.path.join(SCRIPT_DIR, "ml1m_sparse_versions_item_count")
USER_COUNT_DIR = os.path.join(SCRIPT_DIR, "ml1m_sparse_versions_user_count")
GRAPH_DIR = os.path.join(SCRIPT_DIR, "Graphs")

# Ensure the Graphs folder exists
os.makedirs(GRAPH_DIR, exist_ok=True)

# -----------------------------------------------------------
# 1. PERFORMANCE GRAPHS (RMSE & Variance)
# -----------------------------------------------------------
def plot_performance_metrics():
    print("Generating Performance Graphs...")
    
    # Load and combine the three results files
    dfs = []
    for file_path in [USER_CF_FILE, ITEM_CF_FILE, MF_FILE]:
        if os.path.exists(file_path):
            dfs.append(pd.read_csv(file_path))
            print(f"Loaded: {os.path.basename(file_path)}")
        else:
            print(f"Warning: Could not find {file_path}")
            
    if not dfs:
        print("No result CSVs found. Skipping performance graphs.")
        return

    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Calculate "Sparsity Ratio" (1.0 - keep_ratio)
    combined_df['sparsity_ratio'] = 1.0 - combined_df['keep_ratio']
    
    # Group by method and sparsity to average out the seeds
    grouped = combined_df.groupby(['method', 'sparsity_ratio']).agg(
        mean_rmse=('rmse', 'mean'),
        std_rmse=('rmse', 'std')
    ).reset_index()

    # Mapping method names for prettier graph legends
    method_labels = {'usercf': 'User-Based kNN', 'itemcf': 'Item-Based kNN', 'biased_mf': 'Matrix Factorization'}
    grouped['method_name'] = grouped['method'].map(method_labels)
    colors = {'User-Based kNN': '#ea4335', 'Item-Based kNN': '#4285f4', 'Matrix Factorization': '#fbbc04'}

    sns.set_theme(style="whitegrid")

    # --- GRAPH 1: Effect of Sparsity on RMSE ---
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped, x='sparsity_ratio', y='mean_rmse', hue='method_name', palette=colors, marker='o', linewidth=2, markersize=8)
    plt.title('Effect of Sparsity on different CF Models (RMSE)', fontsize=16)
    plt.xlabel('Sparsity Ratio (1.0 = 100% Data Removed)', fontsize=12)
    plt.ylabel('Average RMSE', fontsize=12)
    plt.legend(title='Model')
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "1_RMSE_vs_Sparsity.png"), dpi=300)
    plt.close()

    # --- GRAPH 2: Model Stability (Standard Deviation of RMSE) ---
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=grouped, x='sparsity_ratio', y='std_rmse', hue='method_name', palette=colors, marker='s', linewidth=2)
    plt.title('Model Stability: Standard Deviation of RMSE vs Sparsity', fontsize=16)
    plt.xlabel('Sparsity Ratio', fontsize=12)
    plt.ylabel('Standard Deviation (Variance across seeds)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "2_Variance_vs_Sparsity.png"), dpi=300)
    plt.close()

# -----------------------------------------------------------
# 2. LONG TAIL PROBLEM GRAPHS
# -----------------------------------------------------------
def plot_long_tail():
    print("\nGenerating Long Tail Graphs...")
    
    if not os.path.exists(ITEM_COUNT_DIR):
        print(f"Warning: Item count directory not found at {ITEM_COUNT_DIR}. Run mf.cpp to generate these. Skipping Long Tail graphs.")
        return

    # Targeting specific files for the long tail visualization
    target_files = {
        "0% Sparsity": "ml1m_keep_100_seed999.csv",
        "50% Sparsity": "ml1m_keep_50_seed999.csv",
        "99% Sparsity": "ml1m_keep_1_seed999.csv"
    }

    found_files = False
    for title, filename in target_files.items():
        file_path = os.path.join(ITEM_COUNT_DIR, filename)
        if os.path.exists(file_path):
            found_files = True
            df = pd.read_csv(file_path)
            
            # Sort items by rating count descending
            df_sorted = df.sort_values(by='rating_count', ascending=False).reset_index(drop=True)
            mean_ratings = df['rating_count'].mean()

            plt.figure(figsize=(10, 6))
            plt.fill_between(df_sorted.index, df_sorted['rating_count'], color='#4285f4', alpha=0.8, label='Ratings')
            plt.fill_between(df_sorted.index, mean_ratings, color='#f4cccc', alpha=0.8, label='Mean')
            
            plt.title(f'Long Tail Problem For {title}', fontsize=16, color='dimgrey')
            plt.xlabel('Items (Sorted by Popularity)', fontsize=12)
            plt.ylabel('Number of Ratings', fontsize=12)
            
            plt.xticks([]) 
            plt.legend()
            
            clean_title = title.replace("%", "").replace(" ", "_")
            plt.tight_layout()
            plt.savefig(os.path.join(GRAPH_DIR, f"4_LongTail_{clean_title}.png"), dpi=300)
            plt.close()
            print(f"Generated Long Tail graph for {title}")
    
    if not found_files:
        print("Warning: Could not find the specific 100%, 50%, or 1% seed999 files in the item_count folder.")

# -----------------------------------------------------------
# 3. SPARSITY ASYMMETRY GRAPH (User vs Item at 80%)
# -----------------------------------------------------------
def plot_user_vs_item_asymmetry(target_filename="ml1m_keep_20_seed999.csv"):
    print("\nGenerating User vs Item Asymmetry Graph...")
    
    user_file = os.path.join(USER_COUNT_DIR, target_filename)
    item_file = os.path.join(ITEM_COUNT_DIR, target_filename)
    
    if not (os.path.exists(user_file) and os.path.exists(item_file)):
        print(f"Warning: Could not find {target_filename} in both user and item folders.")
        print("Make sure you generated the 80% sparsity counts using mf.cpp.")
        return

    # Load and sort User data
    user_df = pd.read_csv(user_file)
    user_sorted = user_df.sort_values(by='rating_count', ascending=False).reset_index(drop=True)
    user_mean = user_df['rating_count'].mean()

    # Load and sort Item data
    item_df = pd.read_csv(item_file)
    item_sorted = item_df.sort_values(by='rating_count', ascending=False).reset_index(drop=True)
    item_mean = item_df['rating_count'].mean()

    # Create a side-by-side plot (1 row, 2 columns)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- LEFT GRAPH: User Tail ---
    axes[0].fill_between(user_sorted.index, user_sorted['rating_count'], color='#4285f4', alpha=0.9, label='Ratings')
    axes[0].fill_between(user_sorted.index, user_mean, color='#ea4335', alpha=0.7, label='Mean')
    axes[0].set_title('User vs Rating Count for 80% Sparsity', fontsize=16, color='dimgrey')
    axes[0].set_xlabel('Users', fontsize=12)
    axes[0].set_ylabel('Ratings', fontsize=12)
    axes[0].set_xticks([])
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
    
    # Add text annotation
    axes[0].text(len(user_sorted)*0.5, user_mean + max(user_sorted['rating_count'])*0.2, 
                 "Thicker tail; more\ninteractions preserved", 
                 ha='center', va='center', color='darkred', fontsize=14)

    # --- RIGHT GRAPH: Item Tail ---
    axes[1].fill_between(item_sorted.index, item_sorted['rating_count'], color='#4285f4', alpha=0.9, label='Ratings')
    axes[1].fill_between(item_sorted.index, item_mean, color='#ea4335', alpha=0.7, label='Mean')
    axes[1].set_title('Item vs Rating Count for 80% Sparsity', fontsize=16, color='dimgrey')
    axes[1].set_xlabel('Items', fontsize=12)
    axes[1].set_ylabel('Number of Ratings', fontsize=12)
    axes[1].set_xticks([])
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2, frameon=False)
    
    # Add text annotation
    axes[1].text(len(item_sorted)*0.5, item_mean + max(item_sorted['rating_count'])*0.2, 
                 "Thinner tail, less\ninteractions preserved", 
                 ha='center', va='center', color='darkred', fontsize=14)

    # Remove top and right borders for a cleaner look
    sns.despine(fig=fig)
    
    plt.tight_layout()
    plt.savefig(os.path.join(GRAPH_DIR, "5_Sparsity_Asymmetry_80.png"), dpi=300)
    plt.close()
    print("Generated Asymmetry graph successfully.")


if __name__ == "__main__":
    plot_performance_metrics()
    plot_long_tail()
    
    # Note: Ensure the 80% sparsity file exists or change the default filename below!
    plot_user_vs_item_asymmetry(target_filename="ml1m_keep_20_seed999.csv")
    
    print(f"\nSuccess! All graphs have been saved to the '{GRAPH_DIR}' folder.")