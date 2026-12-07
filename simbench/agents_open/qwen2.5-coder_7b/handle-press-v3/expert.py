import numpy as np

class PressHandleController:
    def __init__(self):
        self.target_z = 0.075
        self.gripper_opening = 1.0
        self.close_threshold = 0.01
        self.close_speed = 0.1
        self.open_speed = 0.1

    def reset(self):
        self.target_z = 0.075
        self.gripper_opening = 1.0

    def act(self, obs):
        hand_xyz = obs[:3]
        object_xyz = obs[4:7]
        object_quat = obs[7:11]
        goal_xyz = obs[36:39]

        # Move towards the object
        dx = np.clip(10.0 * (object_xyz[0] - hand_xyz[0]), -1, 1)
        dy = np.clip(10.0 * (object_xyz[1] - hand_xyz[1]), -1, 1)
        dz = np.clip(10.0 * (object_xyz[2] - hand_xyz[2]), -1, 1)

        # Close the gripper if the object is close enough
        if np.linalg.norm(object_xyz - hand_xyz) < self.close_threshold:
            self.gripper_opening = 0.0
        else:
            self.gripper_opening = 1.0

        # Move towards the goal if the object is close enough
        if np.linalg.norm(object_xyz - hand_xyz) < self.close_threshold:
            dx = np.clip(10.0 * (goal_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (goal_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (goal_xyz[2] - hand_xyz[2]), -1, 1)

        return np.array([dx, dy, dz, self.gripper_opening])

def make(task):
    return PressHandleController()
