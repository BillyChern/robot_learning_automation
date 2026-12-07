import numpy as np

class PullHandleUpController:
    def __init__(self):
        self.target_height = 0.2  # Target height to pull the handle up to
        self.speed = 0.1  # Speed of movement
        self.threshold = 0.01  # Threshold for considering the task as completed

    def reset(self):
        self.target_height = 0.2  # Reset target height
        return np.array([0.0, 0.0, 0.0, 0.0])  # Return neutral action

    def act(self, obs):
        hand_xyz = obs[:3]
        goal_xyz = obs[36:39]
        
        # Calculate the direction vector from the current hand position to the goal
        direction = np.array(goal_xyz) - np.array(hand_xyz)
        
        # Calculate the distance to the goal
        distance = np.linalg.norm(direction)
        
        # If the distance is less than the threshold, consider the task as completed
        if distance < self.threshold:
            return np.array([0.0, 0.0, 0.0, 0.0])  # Return neutral action
        
        # Calculate the action to move the hand towards the goal
        action = np.clip(direction * self.speed / distance, -1, 1)
        
        return action

def make(task):
    return PullHandleUpController()
