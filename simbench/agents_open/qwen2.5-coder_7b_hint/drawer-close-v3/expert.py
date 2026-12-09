import numpy as np

class DrawerPushController:
    def __init__(self):
        self.phase = 0
        self.open_gripper = True
        self.close_gripper = False
        self.pushing = False
        self.target_y = None
        self.target_z = None

    def reset(self):
        self.phase = 0
        self.open_gripper = True
        self.close_gripper = False
        self.pushing = False
        self.target_y = None
        self.target_z = None

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        object1_x, object1_y, object1_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move to object
            dx = np.clip(10.0 * (object1_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (object1_y - hand_y - 0.06), -1, 1)
            dz = np.clip(10.0 * (object1_z - hand_z + 0.10), -1, 1)
            effort = 0.0 if self.open_gripper else -1.0
            if np.abs(dy) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 1
                self.open_gripper = False
                self.close_gripper = True
            return np.array([dx, dy, dz, effort])

        elif self.phase == 1:
            # Descend to object
            dx = np.clip(10.0 * (object1_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (object1_y - hand_y - 0.06), -1, 1)
            dz = np.clip(10.0 * (object1_z - hand_z), -1, 1)
            effort = 0.0 if self.open_gripper else -1.0
            if np.abs(dy) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 2
                self.open_gripper = False
                self.close_gripper = True
            return np.array([dx, dy, dz, effort])

        elif self.phase == 2:
            # Push in to goal
            if self.target_y is None or self.target_z is None:
                self.target_y = goal_y + 0.05
                self.target_z = goal_z
            dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (self.target_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_z), -1, 1)
            effort = 0.0 if self.open_gripper else -1.0
            if np.abs(dx) < 0.01 and np.abs(dy) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 3
                self.open_gripper = False
                self.close_gripper = True
            return np.array([dx, dy, dz, effort])

        elif self.phase == 3:
            # Check if object is within goal
            if np.abs(object1_y - goal_y) < 0.055 and np.abs(object1_z - goal_z) < 0.055:
                return np.array([0.0, 0.0, 0.0, 0.0])
            else:
                dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
                dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
                dz = np.clip(10.0 * (goal_z - hand_z), -1, 1)
                effort = 0.0 if self.open_gripper else -1.0
                return np.array([dx, dy, dz, effort])

def make(task):
    return DrawerPushController()
