import numpy as np

class DoorLockController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.lock_position = None

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.lock_position = None

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        lock_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to lock position with offset
            target_xyz = np.array([lock_xyz[0] - 0.02, lock_xyz[1] - 0.03, lock_xyz[2] + 0.10])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 1.0)  # Close the gripper
            self.steps += 1
            if self.steps >= 5:
                self.phase = 1
                self.lock_position = lock_xyz
        elif self.phase == 1:
            # Move straight down to lock position
            target_xyz = np.array([self.lock_position[0] - 0.02, self.lock_position[1] - 0.03, 0.05])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 1.0)  # Keep the gripper closed
            self.steps += 1
            if np.isclose(hand_xyz[2], target_xyz[2], atol=0.01):
                self.phase = 2
        elif self.phase == 2:
            # Move to the correct z coordinate
            target_xyz = np.array([self.lock_position[0] - 0.02, self.lock_position[1] - 0.03, goal_xyz[2]])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 1.0)  # Keep the gripper closed
            self.steps += 1
            if np.isclose(hand_xyz[2], target_xyz[2], atol=0.01):
                self.phase = 3
        elif self.phase == 3:
            # Hold the position
            action = np.zeros(4)
            action[3] = 1.0  # Keep the gripper closed

        return action

def make(task):
    return DoorLockController()
