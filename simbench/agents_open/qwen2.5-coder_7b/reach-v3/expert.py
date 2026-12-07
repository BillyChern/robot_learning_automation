import numpy as np

class MoveToGoalController:
    def __init__(self):
        self.target_pos = None
        self.target_opening = 1.0
        self.step_count = 0
        self.max_steps = 500

    def reset(self):
        self.target_pos = None
        self.step_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        if self.target_pos is None:
            self.target_pos = obs[36:39]

        current_pos = obs[:3]
        current_opening = obs[3]
        target_pos = self.target_pos

        dx = np.clip(10.0 * (target_pos[0] - current_pos[0]), -1, 1)
        dy = np.clip(10.0 * (target_pos[1] - current_pos[1]), -1, 1)
        dz = np.clip(10.0 * (target_pos[2] - current_pos[2]), -1, 1)
        effort = 0.0  # No need to change the opening in this task

        self.step_count += 1
        if self.step_count >= self.max_steps:
            return np.array([0.0, 0.0, 0.0, 0.0])

        return np.array([dx, dy, dz, effort])

def make(task):
    return MoveToGoalController()
