import numpy as np

class DrawerController:
    def __init__(self):
        self.phase = 0
        self.handle_pos = None
        self.goal_pos = None
        self.opened = False

    def reset(self, obs):
        self.phase = 0
        self.handle_pos = obs[4:7]
        self.goal_pos = obs[36:39]
        self.opened = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[0:3]
        hand_opening = obs[3]
        handle_pos = obs[4:7]
        goal_pos = obs[36:39]

        if not self.opened:
            if self.phase == 0:
                # Move to handle and open gripper
                dx = np.clip(10.0 * (self.handle_pos[0] - hand_pos[0]), -1, 1)
                dy = np.clip(10.0 * (self.handle_pos[1] - hand_pos[1]), -1, 1)
                dz = np.clip(10.0 * (self.handle_pos[2] - hand_pos[2]), -1, 1)
                effort = 1.0
                if np.linalg.norm([dx, dy, dz]) < 0.01:
                    self.phase = 1
                    self.opened = True
                return np.array([dx, dy, dz, effort])
            elif self.phase == 1:
                # Move up slightly
                dz = np.clip(10.0 * (self.handle_pos[2] + 0.10 - hand_pos[2]), -1, 1)
                effort = 0.0
                if np.abs(dz) < 0.01:
                    self.phase = 2
                return np.array([0.0, 0.0, dz, effort])
        else:
            # Move to goal in -y while keeping x and z fixed
            dy = np.clip(10.0 * (self.goal_pos[1] - hand_pos[1]), -1, 1)
            effort = 0.0
            if np.abs(dy) < 0.03:
                return np.array([0.0, 0.0, 0.0, 0.0])
            return np.array([0.0, dy, 0.0, effort])

def make(task):
    return DrawerController()
