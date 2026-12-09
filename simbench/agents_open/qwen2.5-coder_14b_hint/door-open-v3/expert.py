import numpy as np

class DoorOpener:
    def __init__(self):
        self.phase = 0
        self.steps = 0

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        handle_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Move hand to handle position + 0.12m z
            target_xyz = np.array([handle_xyz[0], handle_xyz[1], handle_xyz[2] + 0.12])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = -1  # Open gripper
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 1
                self.steps = 0
        elif self.phase == 1:  # Descend to exactly the handle position
            target_xyz = handle_xyz
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = -1  # Keep gripper open
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
                self.steps = 0
        elif self.phase == 2:  # Close gripper
            action = np.zeros(4)
            action[3] = 1  # Close gripper
            if hand_opening < 0.01:
                self.phase = 3
        elif self.phase == 3:  # Pull the handle towards the goal
            target_xyz = np.array([goal_xyz[0], goal_xyz[1] - 0.02, goal_xyz[2]])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = 1  # Keep gripper closed
            self.steps += 1
            if np.linalg.norm(handle_xyz[:2] - goal_xyz[:2]) < 0.08 or self.steps > 150:
                self.phase = 4  # Success or timeout

        return action

def make(task):
    return DoorOpener()
