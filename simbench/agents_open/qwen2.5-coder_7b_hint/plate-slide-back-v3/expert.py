import numpy as np

class SlidePlateController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.05
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.target_z = 0.05
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.10, 0.0])  # Initial action: move hand up by 10 cm

    def act(self, obs):
        hand = obs[:3]
        plate = obs[4:7]
        goal = obs[36:39]

        if not self.goal_reached:
            if self.phase == 0:
                # Move hand to plate + (0, 0, 0.10)
                dx = np.clip(10.0 * (plate[0] - hand[0]), -1, 1)
                dy = np.clip(10.0 * (plate[1] - hand[1]), -1, 1)
                dz = np.clip(10.0 * (plate[2] - hand[2] + 0.10), -1, 1)
                action = np.array([dx, dy, dz, 0.0])
                if np.linalg.norm(action[:3]) < 0.01:
                    self.phase = 1
            elif self.phase == 1:
                # Descend onto the plate (target plate z, hand stops at 0.05 resting on it)
                dz = np.clip(10.0 * (self.target_z - hand[2]), -1, 1)
                action = np.array([0.0, 0.0, dz, 0.0])
                if np.abs(hand[2] - self.target_z) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Drive the hand to goal + (0, 0, 0.01) for about 100 steps
                dx = np.clip(10.0 * (goal[0] - hand[0]), -1, 1)
                dy = np.clip(10.0 * (goal[1] - hand[1]), -1, 1)
                dz = np.clip(10.0 * (goal[2] - hand[2] + 0.01), -1, 1)
                action = np.array([dx, dy, dz, 0.0])
                if np.linalg.norm(action[:3]) < 0.01:
                    self.goal_reached = True
        else:
            # If goal is reached, keep the hand at the goal position
            dx = np.clip(10.0 * (goal[0] - hand[0]), -1, 1)
            dy = np.clip(10.0 * (goal[1] - hand[1]), -1, 1)
            dz = np.clip(10.0 * (goal[2] - hand[2]), -1, 1)
            action = np.array([dx, dy, dz, 0.0])

        return action

def make(task):
    return SlidePlateController()
