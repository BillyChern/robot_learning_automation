import numpy as np

class DialRotator:
    def __init__(self):
        self.phase = 0
        self.rim_start = None
        self.goal = None

    def reset(self):
        self.phase = 0
        self.rim_start = None
        self.goal = None

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Close the gripper
            action = np.array([0, 0, 0, 1])
            self.rim_start = object1_xyz
            self.goal = goal_xyz
            self.phase = 1
        elif self.phase == 1:
            # Move hand to rim position
            target_xyz = np.array([self.rim_start[0] - 0.04, self.rim_start[1] + 0.01, 0.2])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(hand_xyz - target_xyz) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            # Descend to hand z 0.08-0.10 at rim
            target_xyz = np.array([self.rim_start[0] - 0.04, self.rim_start[1] + 0.01, 0.09])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(hand_xyz - target_xyz) < 0.01:
                self.phase = 3
        elif self.phase == 3:
            # Sweep the hand to rim_start + (0.10, 0.06) at the same z
            target_xyz = np.array([self.rim_start[0] + 0.10, self.rim_start[1] + 0.06, 0.09])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(hand_xyz - target_xyz) < 0.01:
                self.phase = 4
        elif self.phase == 4:
            # Check if the rim point is within 0.07 of the goal
            if np.linalg.norm(object1_xyz - self.goal) < 0.07:
                action = np.array([0, 0, 0, 0])  # Success, no further action
            else:
                action = np.array([0, 0, 0, 1])  # Keep closing the gripper to ensure contact

        return action

def make(task):
    return DialRotator()
