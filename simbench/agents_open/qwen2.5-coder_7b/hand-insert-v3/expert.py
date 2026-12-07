import numpy as np

class PushBlockIntoHole:
    def __init__(self):
        self.goal = None
        self.last_obs = None
        self.grabbed = False
        self.grabbed_pos = None
        self.grabbed_quat = None
        self.grabbed_dist = None
        self.grabbed_angle = None
        self.grabbed_step = None

    def reset(self, obs):
        self.goal = obs[36:39]
        self.last_obs = obs
        self.grabbed = False
        self.grabbed_pos = None
        self.grabbed_quat = None
        self.grabbed_dist = None
        self.grabbed_angle = None
        self.grabbed_step = None
        return np.zeros(4)

    def act(self, obs):
        if not self.grabbed:
            self.grabbed = True
            self.grabbed_pos = obs[4:7]
            self.grabbed_quat = obs[7:11]
            self.grabbed_dist = np.linalg.norm(obs[4:7] - self.goal)
            self.grabbed_angle = np.arccos(np.clip(np.dot(obs[7:11], np.array([0, 0, 1])), -1, 1))
            self.grabbed_step = 0

        if self.grabbed_dist < 0.01 and self.grabbed_angle < 0.1:
            return np.array([0, 0, 0, -1])  # Open gripper

        dx = self.goal[0] - obs[4]
        dy = self.goal[1] - obs[5]
        dz = self.goal[2] - obs[6]
        effort = 0.1

        if self.grabbed_step < 50:
            return np.array([dx, dy, dz, effort])
        else:
            return np.array([0, 0, 0, -1])  # Open gripper

def make(task):
    return PushBlockIntoHole()
