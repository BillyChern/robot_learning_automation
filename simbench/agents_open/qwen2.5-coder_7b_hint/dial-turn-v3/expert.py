import numpy as np

class DialRotationController:
    def __init__(self):
        self.phase = 0
        self.rim_start = None
        self.goal = None
        self.target_z = None

    def reset(self):
        self.phase = 0
        self.rim_start = None
        self.goal = None
        self.target_z = None
        return np.array([0.0, 0.0, 0.0, 1.0])  # Close the gripper

    def act(self, obs):
        hand = obs[:3]
        object1 = obs[4:7]
        goal = obs[36:39]

        if self.phase == 0:
            # Phase 0: Move hand to rim
            self.rim_start = object1.copy()
            self.target_z = 0.08
            dx = np.clip(10.0 * (self.rim_start[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (self.rim_start[1] - hand[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand[2]), -1, 1)
            return np.array([dx, dy, dz, 1.0])  # Close the gripper

        elif self.phase == 1:
            # Phase 1: Descend to hand z 0.08-0.10 at rim
            dz = np.clip(10.0 * (self.target_z - hand[2]), -1, 1)
            return np.array([0.0, 0.0, dz, 1.0])  # Close the gripper

        elif self.phase == 2:
            # Phase 2: Sweep the hand to rim_start + (0.10, 0.06) at the same z
            dx = np.clip(10.0 * (self.rim_start[0] + 0.10 - hand[0]), -1, 1)
            dy = np.clip(10.0 * (self.rim_start[1] + 0.06 - hand[1]), -1, 1)
            return np.array([dx, dy, 0.0, 1.0])  # Close the gripper

        elif self.phase == 3:
            # Phase 3: Check if the rim point is within 0.07 of the goal
            if np.linalg.norm(object1 - goal) < 0.07:
                return np.array([0.0, 0.0, 0.0, 0.0])  # Stop
            else:
                return np.array([0.0, 0.0, 0.0, 1.0])  # Close the gripper

        return np.array([0.0, 0.0, 0.0, 1.0])  # Close the gripper

def make(task):
    return DialRotationController()
