import numpy as np

class PuckPicker:
    def __init__(self):
        self.goal_reached = False
        self.puck_picked = False

    def reset(self):
        self.goal_reached = False
        self.puck_picked = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        puck_pos = obs[4:7]
        goal_pos = obs[36:39]

        if not self.puck_picked:
            # Move towards the puck
            action = np.clip(10.0 * (puck_pos - hand_pos), -1, 1)
            # Close the gripper if we are close to the puck
            if np.linalg.norm(hand_pos - puck_pos) < 0.05:
                action[3] = -1.0
                self.puck_picked = True
        else:
            # Move towards the goal
            action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
            # Open the gripper if we are close to the goal
            if np.linalg.norm(hand_pos - goal_pos) < 0.05:
                action[3] = 1.0
                self.goal_reached = True

        return action

def make(task):
    return PuckPicker()
