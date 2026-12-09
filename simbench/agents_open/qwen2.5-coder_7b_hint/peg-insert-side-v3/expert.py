import numpy as np

class PegInHoleController:
    def __init__(self):
        self.phase = 0
        self.target_y = None
        self.target_z = None
        self.close_steps = 0

    def reset(self):
        self.phase = 0
        self.target_y = None
        self.target_z = None
        self.close_steps = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        object1_x, object1_y, object1_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Open gripper
            return np.array([0.0, 0.0, 0.0, -1.0])

        if self.phase == 1:
            # Move hand to peg + 0.12 z
            target_x = object1_x
            target_y = object1_y
            target_z = object1_z + 0.12
            dx = np.clip(10.0 * (target_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (target_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (target_z - hand_z), -1, 1)
            return np.array([dx, dy, dz, 0.0])

        if self.phase == 2:
            # Descend to z 0.05
            target_z = 0.05
            dy = np.clip(10.0 * (target_z - hand_z), -1, 1)
            return np.array([0.0, dy, 0.0, 0.0])

        if self.phase == 3:
            # Close gripper
            self.close_steps += 1
            if self.close_steps >= 15:
                self.phase = 4
            return np.array([0.0, 0.0, 0.0, 1.0])

        if self.phase == 4:
            # Lift to z 0.25
            target_z = 0.25
            dy = np.clip(10.0 * (target_z - hand_z), -1, 1)
            return np.array([0.0, dy, 0.0, 0.0])

        if self.phase == 5:
            # Move to (goal x + 0.25, goal y, goal z + 0.03)
            target_x = goal_x + 0.25
            target_y = goal_y
            target_z = goal_z + 0.03
            dx = np.clip(10.0 * (target_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (target_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (target_z - hand_z), -1, 1)
            return np.array([dx, dy, dz, 0.0])

        if self.phase == 6:
            # Slide in -x to (goal x + 0.12, goal y, goal z + 0.03)
            target_x = goal_x + 0.12
            target_y = goal_y
            target_z = goal_z + 0.03
            dx = np.clip(10.0 * (target_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (target_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (target_z - hand_z), -1, 1)
            return np.array([dx, dy, dz, 0.0])

        if self.phase == 7:
            # Check if success
            if abs(hand_y - goal_y) < 0.07 and abs(hand_z - goal_z) < 0.07:
                return np.array([0.0, 0.0, 0.0, 0.0])
            else:
                return np.array([0.0, 0.0, 0.0, 0.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return PegInHoleController()
