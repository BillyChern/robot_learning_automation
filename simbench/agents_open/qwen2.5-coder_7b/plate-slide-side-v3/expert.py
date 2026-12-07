import numpy as np

class SlidePlateIntoCabinet:
    def __init__(self):
        self.target_x = None
        self.grabbed = False
        self.grabbing = False
        self.grabbed_at = None

    def reset(self):
        self.target_x = None
        self.grabbed = False
        self.grabbing = False
        self.grabbed_at = None
        return np.zeros(4)

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        object1_x, object1_y, object1_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if not self.grabbed and not self.grabbing:
            if np.linalg.norm(np.array([object1_x, object1_y, object1_z]) - np.array([goal_x, goal_y, goal_z])) < 0.05:
                self.grabbing = True
                self.grabbed_at = np.array([object1_x, object1_y, object1_z])

        if self.grabbing:
            if np.linalg.norm(np.array([object1_x, object1_y, object1_z]) - self.grabbed_at) < 0.01:
                self.grabbed = True
                self.grabbing = False
            else:
                dx = np.clip(10.0 * (self.grabbed_at[0] - hand_x), -1, 1)
                dy = np.clip(10.0 * (self.grabbed_at[1] - hand_y), -1, 1)
                dz = np.clip(10.0 * (self.grabbed_at[2] - hand_z), -1, 1)
                return np.array([dx, dy, dz, 0.0])

        if self.grabbed:
            if np.linalg.norm(np.array([hand_x, hand_y, hand_z]) - np.array([goal_x, goal_y, goal_z])) < 0.05:
                return np.array([0.0, 0.0, 0.0, -1.0])
            else:
                dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
                dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
                dz = np.clip(10.0 * (goal_z - hand_z), -1, 1)
                return np.array([dx, dy, dz, 0.0])

        return np.zeros(4)

def make(task):
    return SlidePlateIntoCabinet()
