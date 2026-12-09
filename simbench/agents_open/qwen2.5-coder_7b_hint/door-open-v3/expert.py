import numpy as np

class DoorOpener:
    def __init__(self):
        self.phase = 0
        self.opening = 1.0
        self.target_handle_pos = None
        self.target_goal_pos = None

    def reset(self):
        self.phase = 0
        self.opening = 1.0
        self.target_handle_pos = None
        self.target_goal_pos = None
        return np.array([0.0, 0.0, 0.0, self.opening])

    def act(self, obs):
        hand_pos = obs[:3]
        handle_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move to handle position + 0.12 m z
            target_pos = handle_pos + np.array([0.0, 0.0, 0.12])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = -1.0  # Open gripper
            self.target_handle_pos = target_pos
            self.phase = 1
        elif self.phase == 1:
            # Descend to exactly the handle position
            action = np.clip(10.0 * (handle_pos - hand_pos), -1, 1)
            action[3] = -1.0  # Open gripper
            if np.linalg.norm(handle_pos - hand_pos) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            # Drive the hand toward the goal point
            target_pos = np.array([goal_pos[0] - 0.02, goal_pos[1], goal_pos[2]])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action[3] = -1.0  # Open gripper
            if np.linalg.norm(target_pos - hand_pos) < 0.01:
                self.phase = 3
        elif self.phase == 3:
            # Close the gripper
            action = np.array([0.0, 0.0, 0.0, -1.0])
        else:
            action = np.array([0.0, 0.0, 0.0, 0.0])

        return action

def make(task):
    return DoorOpener()
