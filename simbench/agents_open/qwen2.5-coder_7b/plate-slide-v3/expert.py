import numpy as np

class SlidePlateIntoCabinet:
    def __init__(self):
        self.target_xyz = None
        self.grabbed = False
        self.grabbing = False
        self.grabbed_at = None

    def reset(self):
        self.target_xyz = None
        self.grabbed = False
        self.grabbing = False
        self.grabbed_at = None
        return np.zeros(4)

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.target_xyz is None:
            self.target_xyz = goal_xyz

        if not self.grabbed and not self.grabbing:
            # Move towards the object
            dx = np.clip(10.0 * (object1_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (object1_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (object1_xyz[2] - hand_xyz[2]), -1, 1)
            effort = 0.0
            return np.array([dx, dy, dz, effort])

        if not self.grabbed and self.grabbing:
            # Close the gripper
            effort = 1.0
            return np.array([0.0, 0.0, 0.0, effort])

        if self.grabbed:
            # Move towards the target
            dx = np.clip(10.0 * (self.target_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (self.target_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_xyz[2] - hand_xyz[2]), -1, 1)
            effort = 0.0
            return np.array([dx, dy, dz, effort])

        return np.zeros(4)

def make(task):
    return SlidePlateIntoCabinet()
