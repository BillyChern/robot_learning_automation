import numpy as np

class SawyerPushController:
    def __init__(self):
        self.phase = 0
        self.step_count = 0
        self.target_z = 0.05
        self.close_gripper_steps = 15

    def reset(self):
        self.phase = 0
        self.step_count = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to puck position + 0.12m z with gripper open
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], object1_xyz[2] + 0.12])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, -1)  # Open gripper
            if np.linalg.norm(hand_xyz - target_xyz) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Descend to the puck
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], self.target_z])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, -1)  # Open gripper
            if hand_xyz[2] <= self.target_z + 0.01:
                self.phase = 2
                self.step_count = 0
        elif self.phase == 2:
            # Close gripper
            action = np.array([0, 0, 0, 1])  # Close gripper
            self.step_count += 1
            if self.step_count >= self.close_gripper_steps:
                self.phase = 3
        elif self.phase == 3:
            # Raise hand to z 0.05-0.06
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], 0.055])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 1)  # Keep gripper closed
            if hand_xyz[2] >= 0.055 - 0.01:
                self.phase = 4
        elif self.phase == 4:
            # Move hand xy to the goal xy
            target_xyz = np.array([goal_xyz[0], goal_xyz[1], 0.055])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action = np.append(action, 1)  # Keep gripper closed
            if np.linalg.norm(hand_xyz[:2] - goal_xyz[:2]) < 0.05:
                self.phase = 5
        else:
            # Wait for success
            action = np.array([0, 0, 0, 1])  # Keep gripper closed

        return action

def make(task):
    return SawyerPushController()
