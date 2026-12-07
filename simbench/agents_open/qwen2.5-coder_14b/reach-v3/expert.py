import numpy as np

class SawyerController:
    def __init__(self):
        self.goal_tolerance = 0.01  # Tolerance for considering the goal reached

    def reset(self):
        # Reset any internal state if necessary
        pass

    def act(self, obs):
        # Extract relevant information from the observation
        hand_position = obs[:3]
        goal_position = obs[36:39]

        # Calculate the direction vector to the goal
        direction_to_goal = goal_position - hand_position

        # Normalize the direction vector to get a unit vector
        direction_to_goal /= np.linalg.norm(direction_to_goal)

        # Scale the direction vector by a factor to control the speed
        movement = 0.1 * direction_to_goal

        # Ensure the movement is within the action bounds
        movement = np.clip(movement, -1, 1)

        # Set the finger effort to 0 (no change in gripper opening)
        finger_effort = 0.0

        # Return the action as a numpy array
        return np.array([movement[0], movement[1], movement[2], finger_effort])

def make(task):
    return SawyerController()
