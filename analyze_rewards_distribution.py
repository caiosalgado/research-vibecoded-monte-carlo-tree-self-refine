#!/usr/bin/env python3
"""
Interactive MCTS Rewards Distribution Analysis
Analyzes reward distributions from MCTS execution logs
"""
# %%
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

# Load and examine the MCTS execution log
def load_mcts_log(filepath: str) -> Dict[str, Any]:
    """Load MCTS execution log from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

# Load the specific log file
log_file = "results/mcts_execution_log_mergeKLists_20250622_041745.json"
data = load_mcts_log(log_file)

# Extract all rewards from the execution log
def extract_all_rewards(data: Dict[str, Any]) -> Dict[str, List[float]]:
    """Extract all types of rewards from the MCTS execution log"""
    
    all_q_list_rewards = []  # All individual rewards from q_lists
    final_rewards = []       # Final reward for each node
    
    for node_name, node_data in data['nodes'].items():
        if node_name == "None":
            continue
            
        q_list = node_data.get('q_list', [])
        if q_list:
            all_q_list_rewards.extend(q_list)
        
        final_reward = node_data.get('final_reward', 0.0)
        if final_reward != 0.0:
            final_rewards.append(final_reward)
    
    return {
        'all_q_list_rewards': all_q_list_rewards,
        'final_rewards': final_rewards
    }

# Extract rewards
rewards_data = extract_all_rewards(data)
all_rewards = rewards_data['all_q_list_rewards']
final_rewards = rewards_data['final_rewards']

# Print statistics
if all_rewards and final_rewards:
    print("\nQ-List Rewards Statistics:")
    print(f"Count: {len(all_rewards)}")
    print(f"Mean: {np.mean(all_rewards):.4f}")
    print(f"Mode: {float(pd.Series(all_rewards).mode()[0]):.4f}")
    print(f"Minimum: {np.min(all_rewards):.4f}")
    print(f"Maximum: {np.max(all_rewards):.4f}")
    print(f"Standard Deviation: {np.std(all_rewards):.4f}")
    
    print("\nFinal Rewards Statistics:")
    print(f"Count: {len(final_rewards)}")
    print(f"Mean: {np.mean(final_rewards):.4f}")
    print(f"Mode: {float(pd.Series(final_rewards).mode()[0]):.4f}")
    print(f"Minimum: {np.min(final_rewards):.4f}")
    print(f"Maximum: {np.max(final_rewards):.4f}")
    print(f"Standard Deviation: {np.std(final_rewards):.4f}")

    # Plot KDE
    plt.figure(figsize=(10, 6))
    sns.kdeplot(all_rewards, label='All Q-List Rewards', alpha=0.7)
    sns.kdeplot(final_rewards, label='Final Rewards', alpha=0.7)
    plt.title('Kernel Density Estimation of Rewards')
    plt.xlabel('Reward Value')
    plt.legend()
    plt.show()
# %%
