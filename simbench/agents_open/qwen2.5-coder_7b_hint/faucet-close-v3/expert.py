import numpy as np

class FaucetController:
    def __init__(self):
        self.phase = 0
        self.target_handle = np.array([-0.166, 0.821, 0.125])
        self.target_goal = np.array([-0.258, 0.801, 0.125])
        self.handle_pos = np.array([0.024, 0.646, 0.114])
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.handle_pos = np.array([0.024, 0.646, 0.114])
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[0:3]
        hand_opening = obs[3]
        handle_pos = obs[4:7]
        goal_pos = obs[36:39]

        if not self.goal_reached:
            if self.phase == 0:
                # Move hand to handle
                dx = np.clip(10.0 * (self.handle_pos[0] - hand_pos[0]), -1, 1)
                dy = np.clip(10.0 * (self.handle_pos[1] - hand_pos[1]), -1, 1)
                dz = np.clip(10.0 * (self.handle_pos[2] - hand_pos[2]), -1, 1)
                effort = 0.0
                if np.linalg.norm([dx, dy, dz]) < 0.05:
                    self.phase = 1
            elif self.phase == 1:
                # Descend to handle
                dx = np.clip(10.0 * (self.handle_pos[0] - hand_pos[0]), -1, 1)
                dy = np.clip(10.0 * (self.handle_pos[1] - hand_pos[1]), -1, 1)
                dz = np.clip(10.0 * (self.handle_pos[2] - hand_pos[2]), -1, 1)
                effort = 0.0
                if np.linalg.norm([dx, dy, dz]) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Drive hand to goal
                dx = np.clip(10.0 * (self.target_goal[0] - hand_pos[0]), -1, 1)
                dy = np.clip(10.0 * (self.target_goal[1] - hand_pos[1]), -1, 1)
                dz = np.clip(10.0 * (self.target_goal[2] - hand_pos[2]), -1, 1)
                effort = 0.0
                if np.linalg.norm([dx, dy, dz]) < 0.07:
                    self.goal_reached = True
        else:
            # Maintain goal position
            dx = 0.0
            dy = 0.0
            dz = 0.0
            effort = 0.0

        return np.array([dx, dy, dz, effort])

def make(task):
    return FaucetController()
