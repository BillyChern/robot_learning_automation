import numpy as np

class SlidePlateController:
    def __init__(self):
        self.target_x = None
        self.grabbed = False
        self.grabbed_pos = None
        self.grabbed_quat = None
        self.grabbed_offset = None
        self.grabbed_time = None
        self.grabbed_steps = 0

    def reset(self):
        self.target_x = None
        self.grabbed = False
        self.grabbed_pos = None
        self.grabbed_quat = None
        self.grabbed_offset = None
        self.grabbed_time = None
        self.grabbed_steps = 0
        return np.zeros(4)

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        object1_x, object1_y, object1_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if not self.grabbed:
            # Grab the plate if it is within reach
            if np.linalg.norm([hand_x - object1_x, hand_y - object1_y, hand_z - object1_z]) < 0.05:
                self.grabbed = True
                self.grabbed_pos = np.array([object1_x, object1_y, object1_z])
                self.grabbed_quat = obs[7:11]
                self.grabbed_offset = np.array([hand_x - object1_x, hand_y - object1_y, hand_z - object1_z])
                self.grabbed_time = 0
                self.grabbed_steps = 0
                return np.array([0, 0, 0, -1])  # Open the gripper

        if self.grabbed:
            # Move the gripper towards the goal
            if self.grabbed_steps < 100:
                dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
                dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
                dz = np.clip(10.0 * (goal_z - hand_z), -1, 1)
                return np.array([dx, dy, dz, 0])  # Close the gripper
            else:
                self.grabbed = False
                return np.array([0, 0, 0, 1])  # Open the gripper

        return np.array([0, 0, 0, 0])

def make(task):
    return SlidePlateController()
