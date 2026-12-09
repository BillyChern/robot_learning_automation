import numpy as np

class LockDoorController:
    def __init__(self):
        self.phase = 0
        self.lock_z = None
        self.lock_x = None
        self.lock_y = None
        self.close_gripper = False

    def reset(self):
        self.phase = 0
        self.lock_z = None
        self.lock_x = None
        self.lock_y = None
        self.close_gripper = False
        return np.array([0.0, 0.0, 0.0, 1.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        lock_z = obs[36]
        lock_x = obs[37]
        lock_y = obs[38]

        if self.phase == 0:
            # Move hand to lock + offset
            dx = np.clip(10.0 * (lock_x - 0.02 - hand_x), -1, 1)
            dy = np.clip(10.0 * (lock_y - 0.03 - hand_y), -1, 1)
            dz = np.clip(10.0 * (lock_z + 0.10 - hand_z), -1, 1)
            if np.abs(dx) < 0.01 and np.abs(dy) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 1
                self.lock_z = lock_z
                self.lock_x = lock_x
                self.lock_y = lock_y
            return np.array([dx, dy, dz, 0.0])

        elif self.phase == 1:
            # Move straight down to (lock x - 0.02, lock y - 0.03, z 0.05)
            dx = np.clip(10.0 * (lock_x - 0.02 - hand_x), -1, 1)
            dy = np.clip(10.0 * (lock_y - 0.03 - hand_y), -1, 1)
            dz = np.clip(10.0 * (0.05 - hand_z), -1, 1)
            if np.abs(dx) < 0.01 and np.abs(dy) < 0.01 and np.abs(dz) < 0.01:
                self.phase = 2
            return np.array([dx, dy, dz, 0.0])

        elif self.phase == 2:
            # Hold the position
            return np.array([0.0, 0.0, 0.0, 0.0])

    def make(task):
        return LockDoorController()
