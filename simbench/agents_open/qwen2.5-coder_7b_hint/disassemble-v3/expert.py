import numpy as np

class NutLifter:
    def __init__(self):
        self.phase = 0
        self.opening = 1.0
        self.close_steps = 0

    def reset(self):
        self.phase = 0
        self.opening = 1.0
        self.close_steps = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        obj1_x, obj1_y, obj1_z = obs[4], obs[5], obs[6]
        goal_z = obs[36]

        if self.phase == 0:
            # Move to the handle of the nut
            dx = np.clip(10.0 * (obj1_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (obj1_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (obj1_z + 0.12 - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 1
                dz = 0.0
            return np.array([dx, dy, dz, effort])

        elif self.phase == 1:
            # Descend near the peg
            dz = np.clip(10.0 * (0.05 - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 2
                dz = 0.0
            return np.array([0.0, 0.0, dz, effort])

        elif self.phase == 2:
            # Close the gripper
            effort = -1.0
            self.close_steps += 1
            if self.close_steps >= 15:
                self.phase = 3
                effort = 0.0
            return np.array([0.0, 0.0, 0.0, effort])

        elif self.phase == 3:
            # Lift straight up to goal height
            dz = np.clip(10.0 * (goal_z - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 4
                dz = 0.0
            return np.array([0.0, 0.0, dz, effort])

        elif self.phase == 4:
            # Final lift to ensure object is above goal
            dz = np.clip(10.0 * (0.30 - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 5
                dz = 0.0
            return np.array([0.0, 0.0, dz, effort])

        elif self.phase == 5:
            # Maintain final position
            return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return NutLifter()
