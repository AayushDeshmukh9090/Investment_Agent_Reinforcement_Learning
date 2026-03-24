import a_investment_mdp as mdp
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_optimal_policy():
    
    try:
        df_values = pd.read_csv('value_table.csv')
    except FileNotFoundError:
        print("Error: 'value_table.csv' not found.")
        print("Please run 'run_value_iteration.py' first!")
        exit()

    # Rebuild:
    V = {}
    for _, row in df_values.iterrows():
        if row['level'] == 'TERMINAL':
            V[mdp.TERMINAL_STATE] = row['value']
        else:
            state_key = (int(row['level']), int(row['profit_bin']))
            V[state_key] = row['value']
    
  
    all_states = mdp.get_all_states()
    all_actions = mdp.ACTIONS
    discount_factor = mdp.GAMMA
    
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
    
    print("Optimal policy is ready!!!")
    return optimal_policy

def create_dumb_policies():
    # (This function is the same as before)
    states = mdp.get_all_states()
    safe_policy = {s: mdp.ACTION_CASH_OUT for s in states}
    risky_policy = {s: mdp.ACTION_CONTINUE for s in states}
    return safe_policy, risky_policy

# Now, for the given policy
def simulate_one_game(policy, start_state):
    
    current_level, current_profit_bin = start_state
    real_profit = current_profit_bin 
    
    while current_level <= mdp.TOTAL_INVESTMENT_LEVELS:
        current_state = (current_level, mdp.find_closest_profit_bin(real_profit))
        action = policy[current_state]

        if action == mdp.ACTION_CASH_OUT:
            return real_profit

        level_index = current_level - 1
        prob_success = mdp.PROB_SUCCESS_PER_LEVEL[level_index]
        
        if random.random() < prob_success: #single "gamble" for the current level.
            real_profit += mdp.REWARD_ON_SUCCESS[level_index]
        else:
            real_profit += mdp.PENALTY_ON_FAILURE[level_index]
            
        current_level += 1
        
    return real_profit

#Analysis:

if __name__ == "__main__":
    
    NUM_SIMULATIONS = 10000
    START_STATE = (1, 0)
    
    # 1. Get all policies
    optimal_policy = load_optimal_policy()
    safe_policy, risky_policy = create_dumb_policies()
    
    # 2. Running simulations  
    print(f"\nRunning {NUM_SIMULATIONS} simulations for each policy...")
    results_optimal = [simulate_one_game(optimal_policy, START_STATE) for _ in range(NUM_SIMULATIONS)]
    results_safe = [simulate_one_game(safe_policy, START_STATE) for _ in range(NUM_SIMULATIONS)]
    results_risky = [simulate_one_game(risky_policy, START_STATE) for _ in range(NUM_SIMULATIONS)]
    
    # 3. Results:

    print("\nPolicy Comparison (Based on Average-Profit):")
    print(f"Optimal Policy: {np.mean(results_optimal):.2f}")
    print(f"Risky Policy (Always Continue): {np.mean(results_risky):.2f}")
    print(f"Safe Policy (Always Cash Out): {np.mean(results_safe):.2f}")
    
#Result: Avg-Profit for Optimal policy will always be high as compared to too-risky or too-safe policy