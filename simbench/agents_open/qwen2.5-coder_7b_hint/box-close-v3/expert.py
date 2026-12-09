import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.lid_z = None
        self.goal = None
        self.close_steps = 0

    def reset(self, obs):
        self.phase = 0
        self.lid_z = None
        self.goal = obs[36:39]
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand = obs[:3]
        lid = obs[4:7]
        goal = self.goal

        if self.phase == 0:
            # Phase 0: Open the gripper
            return np.array([0.0, 0.0, 0.0, -1.0])

        if self.phase == 1:
            # Phase 1: Move hand to lid + 0.12 z
            if self.lid_z is None:
                self.lid_z = lid[2] + 0.12
            dx = np.clip(10.0 * (lid[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (lid[1] - hand[1]), -1, 1)
            dz = np.clip(10.0 * (self.lid_z - hand[2]), -1, 1)
            return np.array([dx, dy, dz, 0.0])

        if self.phase == 2:
            # Phase 2: Descend
            dz = np.clip(10.0 * (0.05 - hand[2]), -1, 1)
            return np.array([0.0, 0.0, dz, 0.0])

        if self.phase == 3:
            # Phase 3: Close the gripper
            if self.close_steps < 15:
                return np.array([0.0, 0.0, 0.0, 1.0])
            else:
                self.phase = 4
                self.close_steps = 0
                return np.array([0.0, 0.0, 0.0, 1.0])

        if self.phase == 4:
            # Phase 4: Lift to z 0.25
            dz = np.clip(10.0 * (0.25 - hand[2]), -1, 1)
            return np.array([0.0, 0.0, dz, 0.0])

        if self.phase == 5:
            # Phase 5: Move xy over the goal at z 0.25
            dx = np.clip(10.0 * (goal[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (goal[1] - hand[1]), -1, 1)
            return np.array([dx, dy, 0.0, 0.0])

        if self.phase == 6:
            # Phase 6: Lower the hand to goal z + 0.05
            dz = np.clip(10.0 * (goal[2] + 0.05 - hand[2]), -1, 1)
            return np.array([0.0, 0.0, dz, 0.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerController()
