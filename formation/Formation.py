"""
import numpy as np

def GenerateBasicFormation():


    formation = [
        np.array([-13, 0]),    # Goalkeeper
        np.array([-7, -2]),  # Left Defender
        np.array([-0, 3]),   # Right Defender
        np.array([7, 1]),    # Forward Left
        np.array([12, 0])      # Forward Right
    ]



    # formation = [
    #     np.array([-13, 0]),    # Goalkeeper
    #     np.array([-10, -2]),  # Left Defender
    #     np.array([-11, 3]),   # Center Back Left
    #     np.array([-8, 0]),    # Center Back Right
    #     np.array([-3, 0]),   # Right Defender
    #     np.array([0, 1]),    # Left Midfielder
    #     np.array([2, 0]),    # Center Midfielder Left
    #     np.array([3, 3]),     # Center Midfielder Right
    #     np.array([8, 0]),     # Right Midfielder
    #     np.array([9, 1]),    # Forward Left
    #     np.array([12, 0])      # Forward Right
    # ]

    return formation
"""

import numpy as np

def GenerateBasicFormation(ball_position):
    """
    Generate a dynamic 5-player formation that adjusts based on the ball position.
    Input:
        ball_position: np.array([x, y])
    Output:
        formation: list of np.array([x, y]) positions
    """

    # Base positions (neutral state)
    base_formation = [
        np.array([-13, 0]),   # Goalkeeper
        np.array([-7, -2]),   # Left Defender
        np.array([-1, 3]),    # Right Defender
        np.array([7, 1]),     # Forward Left
        np.array([12, 0])     # Forward Right
    ]

    # --- Dynamic adjustment based on ball position ---
    # shift formation in the x (forward/backward) and y (left/right) directions
    shift_x = ball_position[0] * 0.2   # move forward/backward relative to ball
    shift_y = ball_position[1] * 0.1   # shift sideways slightly

    dynamic_formation = [pos + np.array([shift_x, shift_y]) for pos in base_formation]

    return dynamic_formation
