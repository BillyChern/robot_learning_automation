import numpy as np

class BlockPushController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.target_z = 0.12
        self.close_steps = 15
        self.lift_z = 0.10
        self.goal_tolerance = 0.05

    def reset(self):
        self.phase = 0
        self.steps = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        block_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open the gripper
            if hand_opening > 0.9:
                self.phase += 1
            return np.array([0, 0, 0, 1])

        if self.phase == 1:  # Move hand to block + 0.12 z
            target_xyz = np.array([block_xyz[0], block_xyz[1], block_xyz[2] + self.target_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase += 1
            return action

        if self.phase == 2:  # Descend (hand stops near 0.05 z)
            target_xyz = np.array([block_xyz[0], block_xyz[1], 0.05])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase += 1
                self.steps = 0
            return action

        if self.phase == 3:  # Close the gripper
            if self.steps < self.close_steps:
                self.steps += 1
                return np.array([0, 0, 0, -1])
            self.phase += 1
            return np.array([0, 0, 0, 0])

        if self.phase == 4:  # Lift to z 0.10
            target_xyz = np.array([block_xyz[0], block_xyz[1], self.lift_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase += 1
            return action

        if self.phase == 5:  # Move xy to the goal
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], self.lift_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz[:2] - hand_xyz[:2]) < 0.01:
                self.phase += 1
            return action

        if self.phase == 6:  # Descend toward the goal and stay closed
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], 0.05])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            return np.array([action[0], action[1], action[2], 0])

def make(task):
    return BlockPushController()
