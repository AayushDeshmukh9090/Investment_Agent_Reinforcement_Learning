import a_investment_mdp as mdp  
import numpy as np
import pandas as pd


all_states = mdp.get_all_states()
all_actions = mdp.ACTIONS
discount_factor = mdp.GAMMA

# If the values change by less than this, we're "done".
CONVERGENCE_THRESHOLD = 1e-3  # 0.001

# Initialize Value Table (V(s))
# Intital values are 0 for all states.
# V is a dictionary: {state: value}
V = {state: 0.0 for state in all_states}

# Track the changes for the final report
max_changes_per_iteration = []

print("Starting Value Iteration...")
print(f"Total states: {len(all_states)}")

# Value Iteration algo:

iteration_count = 0
while True:
    iteration_count += 1
    
    new_value_table = V.copy()

    max_change_this_iteration = 0.0

    for state in all_states:
      
        if state == mdp.TERMINAL_STATE:
            continue

        # Here we are trying to find best action from this state (using Bellman update rule):
        # We'll calculate the 'score' for each possible action
        scores_for_each_action = {}
        
        for action in all_actions:
            
            total_score_for_this_action = 0.0
            
            possible_outcomes = mdp.get_next_outcomes(state, action)
            
            for (prob, next_state, reward) in possible_outcomes:
                
                #Using Bellman's equation,
                value_of_this_outcome = reward + discount_factor * V[next_state]      
                total_score_for_this_action += prob * (value_of_this_outcome)

            scores_for_each_action[action] = total_score_for_this_action

        # Now, the new value of the state is the best 'score'
        best_value_for_this_state = max(scores_for_each_action.values())
        
        #Update:
        new_value_table[state] = best_value_for_this_state

        # Check how much the value changed
        value_change = abs(best_value_for_this_state - V[state])
        max_change_this_iteration = max(max_change_this_iteration, value_change)


    # Now, update the main Value table for the next iteration
    V = new_value_table
    
    #For final report
    max_changes_per_iteration.append(max_change_this_iteration)

    #  for Convergence:
    if max_change_this_iteration < CONVERGENCE_THRESHOLD:
        print(f"\nConvergence reached after {iteration_count} iterations.")
        break

  # Now, variable 'V' holds the optimal value for every state!

print("\nSaving results...")
# 1.Save the Value Table 'V'
data_to_save = []
for state, value in V.items():
    if state == mdp.TERMINAL_STATE:
        data_to_save.append(("TERMINAL", "TERMINAL", value))
    else:
        level, profit = state
        data_to_save.append((level, profit, value))

df_values = pd.DataFrame(data_to_save, columns=['level', 'profit_bin', 'value'])
df_values.to_csv('value_table.csv', index=False)

# 2.Save convergence data for the plots
df_convergence = pd.DataFrame(max_changes_per_iteration, columns=['max_change'])
df_convergence.to_csv('convergence_data.csv', index=False)

print(f"Successfully saved!!!")

