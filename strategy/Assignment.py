import numpy as np
from strategy import Strategy

def role_assignment(teammate_positions, formation_positions):
    """
    Input:
        teammate_positions : list of (x, y) tuples for teammates
        formation_positions : list of (x, y) tuples for formation target positions
    Output:
        assignment : dict mapping teammate_index (1-based) -> formation_position (tuple)
    """

    n = len(teammate_positions)

    # Step 1: Compute preference lists for each teammate (based on distance)
    teammate_prefs = {}
    for i in range(n):
        distances = []
        for j in range(n):
            dist = np.linalg.norm(np.array(teammate_positions[i]) - np.array(formation_positions[j]))
            distances.append((dist, j))
        # Sort positions by nearest first (lower distance = higher preference)
        distances.sort(key=lambda x: x[0])
        teammate_prefs[i] = [j for _, j in distances]

    # Step 2: Compute preference lists for each formation position (based on distance)
    formation_prefs = {}
    for j in range(n):
        distances = []
        for i in range(n):
            dist = np.linalg.norm(np.array(teammate_positions[i]) - np.array(formation_positions[j]))
            distances.append((dist, i))
        # Sort teammates by nearest first
        distances.sort(key=lambda x: x[0])
        formation_prefs[j] = [i for _, i in distances]

    # Step 3: Initialize everyone as free
    free_teammates = list(range(n))
    current_matches = {j: None for j in range(n)}  # formation -> teammate
    teammate_next_proposal = [0] * n  # index of next formation position to propose to

    # Step 4: Gale-Shapley algorithm
    while free_teammates:
        i = free_teammates[0]  # first free teammate
        j = teammate_prefs[i][teammate_next_proposal[i]]  # next formation position to propose to
        teammate_next_proposal[i] += 1

        # If formation position j is free, assign it
        if current_matches[j] is None:
            current_matches[j] = i
            free_teammates.pop(0)

        else:
            # formation j is currently matched with i2
            i2 = current_matches[j]
            # Check if j prefers new proposer i over current match i2
            if formation_prefs[j].index(i) < formation_prefs[j].index(i2):
                # j prefers new teammate
                current_matches[j] = i
                free_teammates.pop(0)
                free_teammates.append(i2)  # previous match becomes free again
            # else j rejects i (no change)

    # Step 5: Build result mapping (unum -> formation position)
    result = {}
    for j, i in current_matches.items():
        result[i + 1] = formation_positions[j]  # use 1-based indexing

    return result


