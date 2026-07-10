import numpy as np
import nltk

### define tags and vocab
# Define tags 
states = ['O', 'PER', 'LOC', 'ORG'] # O means not an NE

# Define vocabulary
observations = ['John', 'lives', 'in', 'New', 'York', 'and', 'works', 'at', 'Google', '.']

### suppose we have already trained the following
# Transition Probabilities
transition_probs = {
'O': {'O': 0.60, 'PER': 0.05, 'LOC': 0.25, 'ORG': 0.10},
'PER': {'O': 0.90, 'PER': 0.03, 'LOC': 0.05, 'ORG': 0.02},
'LOC': {'O': 0.35, 'PER': 0.02, 'LOC': 0.60, 'ORG': 0.03},
'ORG': {'O': 0.92, 'PER': 0.02, 'LOC': 0.02, 'ORG': 0.04},
}

# Emission Probabilities
emission_probs = {
'O': {
'lives': 0.22, 'in': 0.18, 'and': 0.14, 'works': 0.14, 'at': 0.14, '.': 0.16,
'New': 0.01, 'York': 0.005, 'Google': 0.005, 'John': 0.00},
'PER': {'John': 0.95, 'New': 0.02, 'York': 0.01, 'Google': 0.02},
'LOC': {'New': 0.70, 'York': 0.30, 'John': 0.00, 'Google': 0.00},
'ORG': {'Google': 0.98, 'John': 0.00, 'New': 0.01, 'York': 0.01},
}

# Initial Probabilities (Starting State)
start_probs = {'O': 0.6, 'PER': 0.2, 'LOC': 0.1, 'ORG': 0.1}

# define NER algorithm
def named_entity_recognition(word_list, states, start_probs, transition_probs, emission_probs):
    """
    Performs Named Entity Recognition (NER) using the Viterbi algorithm.

    Parameters:
    -----------
    word_list : list of str
        The input sentence as a list of words.
    states : list of str
        The possible NER tags (e.g., "O", "PER", "LOC", "ORG").
    start_probs : dict
        Probability of starting in each state (e.g., {"O": 0.6, "PER": 0.2, ...}).
    transition_probs : dict
        Probability of transitioning from one state to another.
    emission_probs : dict
        Probability of emitting a word given a state.

    Returns:
    --------
    best_path : list of str
        The most likely sequence of NER tags.
    max_prob : float
        The probability of the best path.
    """

    # Step 1: Initialize Probability Table (Viterbi) and Best Path Tracker
    V = [{}]  # Stores probabilities for each state at each step
    path = {}  # Stores the best path leading to each state

    # Step 2: Initialize Base Case (t=0)
    for state in states:
        # Compute initial probability (start prob × emission prob)
        V[0][state] = start_probs.get(state, 0) * emission_probs[state].get(word_list[0], 0)  # Use 0 probability for unseen words
        # [{'O': 0.0,
        #   'PER': 0.12,
        #   'LOC': 0.005,
        #   'ORG': 0.01}]
        path[state] = [state]  # the best path to each state is that state itself {'O': ['O'], 'PER': ['PER'], 'LOC': ['LOC'], 'ORG': ['ORG']}

    # Step 3: Iterate Through the Sentence (t > 0)
    for t in range(1, len(word_list)):
        V.append({})  # Create a new dictionary for the next time step
        new_path = {}

        # For each current state, find the best previous state that maximizes the path probability
        for curr_state in states:
            max_prob, best_prev_state = max(
                (V[t - 1][prev_state] * transition_probs[prev_state].get(curr_state, 0) * 
                 emission_probs[curr_state].get(word_list[t], 0), prev_state)
                for prev_state in states # for each current states, find the most probable prev step
            )

            # Store the max probability and best path
            V[t][curr_state] = max_prob
            # [{'O': 0.0,
            #   'PER': 0.12,
            #   'LOC': 0.005000000000000001,
            #   'ORG': 0.010000000000000002},
            #  {'O': 0.72, 'PER': 0, 'LOC': 0.24, 'ORG': 0}], the 0.72 means that to get to O in the second step, the highest path prob is 0.72
            new_path[curr_state] = path[best_prev_state] + [curr_state] 
            # {'O': ['PER', 'O'], # and here is the path with the highest path prob for each state in the second step.
            #  'PER': ['PER', 'PER'],
            #  'LOC': ['PER', 'LOC'], 
            #  'ORG': ['PER', 'ORG']}

        # Update path
        path = new_path 

    # Step 4: Choose the Best Final State
    max_prob, best_final_state = max((V[-1][state], state) for state in states)

    return path[best_final_state], max_prob

### test the model
sentence = "John lives in New York and works at Google ."
words = nltk.word_tokenize(sentence)

# Run Viterbi Algorithm
predicted_tags, prob = named_entity_recognition(words, states, start_probs, transition_probs, emission_probs)

# Print Results
print(list(zip(words, predicted_tags)))

# comparison between Viterbi Algorithm and Brute Force (exhaustive search)
# Viterbi Algorithm: store the best subsolution, in line 77-82, the unselected prev state may be a good choice in the long run, 
# but they are delected due to myopic decision.
# Viterbi complexity: O(N^2 × T) (where N = number of states, T = length of sequence)
# exhaustive search: O(N^T) (exponential)
# greedy is O(N × T)
# if there are too many tags, viterbi is slow