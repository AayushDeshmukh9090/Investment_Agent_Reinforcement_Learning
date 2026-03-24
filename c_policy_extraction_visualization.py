import a_investment_mdp as mdp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd 


try:
    df_values = pd.read_csv('value_table.csv')
    df_convergence = pd.read_csv('convergence_data.csv')
    print("Successfully loaded 'value_table.csv' and 'convergence_data.csv'.")
except FileNotFoundError:
    print("Error: Could not find saved files.")
    print("Please run 'run_value_iteration.py' first!")
    exit()

#Rebuilding the Value Table 'V' from the DataFrame
V = {}
for _, row in df_values.iterrows():
    if row['level'] == 'TERMINAL':
        
        V[mdp.TERMINAL_STATE] = row['value']
    else:
       
        state_key = (int(row['level']), int(row['profit_bin']))
        V[state_key] = row['value']

# Rebuilding the convergence list
max_changes_per_iteration = df_convergence['max_change'].tolist()

all_states = mdp.get_all_states()
all_actions = mdp.ACTIONS
discount_factor = mdp.GAMMA

# Policy Extraction:
print("\nExtracting optimal policy...")

optimal_policy = {} 
for state in all_states:
    if state == mdp.TERMINAL_STATE:
        optimal_policy[state] = "N/A"
        continue
    scores_for_each_action = {}
    for action in all_actions:
        total_score_for_this_action = 0.0
        possible_outcomes = mdp.get_next_outcomes(state, action)
        for (prob, next_state, reward) in possible_outcomes:
            value_of_this_outcome = reward + discount_factor * V[next_state]
            total_score_for_this_action += prob * value_of_this_outcome
        scores_for_each_action[action] = total_score_for_this_action
    best_action = max(scores_for_each_action, key=scores_for_each_action.get)
    optimal_policy[state] = best_action
print("... Optimal policy extracted.")


# Visualization Part:
# Plot Convergence
plt.figure(figsize=(10, 6))
plt.plot(max_changes_per_iteration)
plt.title("Value Iteration Convergence")
plt.xlabel("Iteration Number")
plt.ylabel("Maximum Change in Value Function (Delta)")
plt.grid(True)
plt.savefig("convergence_plot.png")
print("Saved: convergence_plot.png")

# Plot Optimal Policy
levels = range(1, mdp.TOTAL_INVESTMENT_LEVELS + 1)
profits = mdp.get_all_profit_bins()

policy_grid = np.zeros((len(profits), len(levels)))
for i, profit_bin in enumerate(profits):
    for j, level in enumerate(levels):
        state = (level, profit_bin)
        if optimal_policy[state] == mdp.ACTION_CONTINUE:
            policy_grid[i, j] = 1

value_grid = np.zeros((len(profits), len(levels)))
for i, profit_bin in enumerate(profits):
    for j, level in enumerate(levels):
        state = (level, profit_bin)
        value_grid[i, j] = V[state]

# Plot 1: The Policy Grid
plt.figure(figsize=(12, 8))
plt.imshow(policy_grid, cmap='coolwarm', aspect='auto', origin='lower')
plt.title("Optimal Investment Policy (Red = Continue, Blue = Cash Out)")
plt.xlabel("Investment Level")
plt.ylabel("Accumulated Profit Bin")
plt.xticks(ticks=np.arange(len(levels)), labels=levels)
plt.yticks(ticks=np.arange(len(profits)), labels=profits)
plt.colorbar(ticks=[0, 1], format=plt.FuncFormatter(lambda val, loc: "Continue" if val == 1 else "Cash Out"))
plt.savefig("policy_plot.png")
print("Saved: policy_plot.png")

# Plot 2: The Value Function Grid
plt.figure(figsize=(12, 8))
plt.imshow(value_grid, cmap='viridis', aspect='auto', origin='lower')
plt.title("Optimal Value Function V(s)")
plt.xlabel("Investment Level")
plt.ylabel("Accumulated Profit Bin")
plt.xticks(ticks=np.arange(len(levels)), labels=levels)
plt.yticks(ticks=np.arange(len(profits)), labels=profits)
plt.colorbar(label="Expected Future Value")
plt.savefig("value_function_plot.png")
print("Saved: value_function_plot.png")
print("\n--- Visualization Complete ---")