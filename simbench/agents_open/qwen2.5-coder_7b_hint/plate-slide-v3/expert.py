import numpy as np

class SlidePlateIntoCabinet:
    def __init__(self):
        self.phase = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 1.0])

    def act(self, obs):
        hand = obs[:3]
        goal = obs[36:]
        object1 = obs[4:7]

        if not self.goal_reached:
            if self.phase == 0:
                # Move hand to plate
                dx = np.clip(10.0 * (object1[0] - hand[0]), -1, 1)
                dy = np.clip(10.0 * (object1[1] - hand[1]), -1, 1)
                dz = np.clip(10.0 * (object1[2] - hand[2]), -1, 1)
                effort = 0.0
                if np.linalg.norm([dx, dy, dz]) < 0.01:
                    self.phase = 1
            elif self.phase == 1:
                # Descend to plate
                dx = 0.0
                dy = np.clip(10.0 * (object1[1] - hand[1]), -1, 1)
                dz = np.clip(10.0 * (0.05 - hand[2]), -1, 1)
                effort = 0.0
                if np.linalg.norm([dy, dz]) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Drive hand to goal
                dx = 0.0
                dy = np.clip(10.0 * (goal[1] - hand[1]), -1, 1)
                dz = np.clip(10.0 * (goal[2] - hand[2]), -1, 1)
                effort = 0.0
                if np.linalg.norm([dy, dz]) < 0.01:
                    self.goal_reached = True
        else:
            # Hold the plate at the goal
            dx = 0.0
            dy = 0.0
            dz = 0.0
            effort = 0.0

        return np.array([dx, dy, dz, effort])

def make(task):
    return SlidePlateIntoCabinet()
