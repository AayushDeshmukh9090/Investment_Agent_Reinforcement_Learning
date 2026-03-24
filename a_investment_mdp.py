import numpy as np

#Core Environment Parameters:

# 1.Levels:
TOTAL_INVESTMENT_LEVELS = 5 

MIN_PROFIT_TRACKED = -50
MAX_PROFIT_TRACKED = 100
PROFIT_BIN_SIZE = 10

# Discount Factor:
GAMMA = 0.9      

# 2.Actions:
# The agent has two choices [cite: 19, 20]
ACTION_CONTINUE = "Continue"
ACTION_CASH_OUT = "Cash Out"
ACTIONS = [ACTION_CONTINUE, ACTION_CASH_OUT]

# 3.Rewards & Transition dynamics:
# As per the project, probability for success decrease and rewards increase. (Greater reward for higher risk!!!)
PROB_SUCCESS_PER_LEVEL = [0.9, 0.75, 0.6, 0.4, 0.2]
REWARD_ON_SUCCESS = [10, 20, 30, 40, 50]
PENALTY_ON_FAILURE = [-15, -25, -35, -45, -55] 

# Define a special state for when the game ends
TERMINAL_STATE = "Game_Over"

def get_all_profit_bins():
   # We define the "bins" for our profit space. 
   # (Otherwise, we end up with an infinite number of possible profit values. We cannot build a table with infinite rows in Value Iteration algo.)
   # We'll track profit from -50 to +100 in steps of 10.
   # e.g., [-50, -40, -30,..., 90, 100]
    return list(range(MIN_PROFIT_TRACKED, MAX_PROFIT_TRACKED + PROFIT_BIN_SIZE, PROFIT_BIN_SIZE))

def get_all_states():
   
    #A state is (level, profit_bin).
    #e.g., [(1, -50), (1, -40), ..., (5, 100), "Game_Over"]
    
    states = [TERMINAL_STATE] # Start with the terminal state
    profit_bins = get_all_profit_bins()
    
    # Add states for each level:
    for level in range(1, TOTAL_INVESTMENT_LEVELS + 1):
        for profit in profit_bins:
            states.append((level, profit))
    return states

def find_closest_profit_bin(real_profit_value):
    
    #input:  real profit value (e.g., 17.5)
    #output: nearest bin (e.g., 20).
    
    profit_bins = get_all_profit_bins()
    

    clipped_profit = np.clip(real_profit_value, MIN_PROFIT_TRACKED, MAX_PROFIT_TRACKED)
    
    # Finding nearest bin
    bin_index = np.abs(np.array(profit_bins) - clipped_profit).argmin()
    return profit_bins[bin_index]

# MDP Logic (Transitions & Rewards):

def get_next_outcomes(state, action):
    
    if state == TERMINAL_STATE:
      # game is already over.
        return [(1.0, TERMINAL_STATE, 0)] 

    current_level, current_profit = state
    
    # Case 1: Agent chooses "Cash Out"
    if action == ACTION_CASH_OUT:
        # The game ends. The agent gets their accumulated profit.
        # (prob, next_state, reward)
        return [(1.0, TERMINAL_STATE, current_profit)]

    # Case 2: Agent chooses "Continue"
    if action == ACTION_CONTINUE:
        
        # Get the probability and rewards for this specific level
        
        level_index = current_level - 1 #(becoz indexing is from 0-5)
        
        prob_success = PROB_SUCCESS_PER_LEVEL[level_index]
        prob_failure = 1.0 - prob_success
        
        success_reward = REWARD_ON_SUCCESS[level_index]
        failure_penalty = PENALTY_ON_FAILURE[level_index]
        
        #Possible outcomes:
        
        #Outcome A: Success
        new_profit_on_success = current_profit + success_reward
        next_profit_bin_success = find_closest_profit_bin(new_profit_on_success)
        
        #Outcome B: Failure
        new_profit_on_failure = current_profit + failure_penalty
        next_profit_bin_failure = find_closest_profit_bin(new_profit_on_failure)

        # Check if this is the last level
        if current_level == TOTAL_INVESTMENT_LEVELS:
            # If it's the last level, the game ends.
            next_state_on_success = TERMINAL_STATE
            next_state_on_failure = TERMINAL_STATE
        else:
            # Otherwise, we move to the next level 
            next_state_on_success = (current_level + 1, next_profit_bin_success)
            next_state_on_failure = (current_level + 1, next_profit_bin_failure)
            
        #Two possible futures based on action
        outcome_success = (prob_success, next_state_on_success, success_reward)
        outcome_failure = (prob_failure, next_state_on_failure, failure_penalty)
        
        return [outcome_success, outcome_failure]

    
    return []