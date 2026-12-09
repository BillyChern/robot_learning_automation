import numpy as np

class NutLifter:
    def __init__(self):
        self.phase = 'open'
        self.steps = 0
        self.target_z = 0.05
        self.lift_z = 0.30
        self.close_steps = 15

    def reset(self):
        self.phase = 'open'
        self.steps = 0
        self.target_z = 0.05
        self.lift_z = 0.30
        self.close_steps = 15

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 'open':
            if hand_opening > 0.9:
                self.phase = 'move_to_handle'
                self.target_z = object1_xyz[2] + 0.12
            return np.array([0, 0, 0, 1])

        elif self.phase == 'move_to_handle':
            dx = np.clip(10.0 * (object1_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (object1_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm([dx, dy, dz]) < 0.01:
                self.phase = 'descend'
            return np.array([dx, dy, dz, -1])

        elif self.phase == 'descend':
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if hand_xyz[2] < self.target_z + 0.01:
                self.phase = 'close'
                self.steps = 0
            return np.array([0, 0, dz, -1])

        elif self.phase == 'close':
            if self.steps < self.close_steps:
                self.steps += 1
                return np.array([0, 0, 0, -1])
            else:
                self.phase = 'lift'
                self.steps = 0
            return np.array([0, 0, 0, 0])

        elif self.phase == 'lift':
            dz = np.clip(10.0 * (self.lift_z - hand_xyz[2]), -1, 1)
            if hand_xyz[2] > self.lift_z - 0.01:
                self.phase = 'done'
            return np.array([0, 0, dz, 0])

        elif self.phase == 'done':
            return np.array([0, 0, 0, 0])

def make(task):
    return NutLifter()
