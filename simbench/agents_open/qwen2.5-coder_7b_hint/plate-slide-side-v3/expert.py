import numpy as np

class SlidePlateIntoCabinet:
    def __init__(self):
        self.phase = 0
        self.target_x = None
        self.target_y = None
        self.target_z = None
        self.grasp_x = None
        self.grasp_y = None
        self.grasp_z = None

    def reset(self):
        self.phase = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        plate_x, plate_y, plate_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move hand to plate
            self.grasp_x = plate_x + 0.06
            self.grasp_y = plate_y
            self.grasp_z = plate_z + 0.10
            self.target_x = plate_x
            self.target_y = plate_y
            self.target_z = plate_z
            self.phase = 1
            return np.array([self.grasp_x - hand_x, self.grasp_y - hand_y, self.grasp_z - hand_z, 0.0])

        elif self.phase == 1:
            # Descend to plate
            self.target_x = plate_x
            self.target_y = plate_y
            self.target_z = plate_z + 0.01
            self.phase = 2
            return np.array([0.0, 0.0, self.target_z - hand_z, 0.0])

        elif self.phase == 2:
            # Drive hand to goal
            self.target_x = goal_x
            self.target_y = goal_y
            self.target_z = goal_z + 0.025
            self.phase = 3
            return np.array([self.target_x - hand_x, self.target_y - hand_y, self.target_z - hand_z, 0.0])

        elif self.phase == 3:
            # Close gripper and check if plate is within 0.07 of goal
            if np.linalg.norm(np.array([hand_x, hand_y, hand_z]) - np.array([goal_x, goal_y, goal_z])) < 0.07:
                return np.array([0.0, 0.0, 0.0, -1.0])  # Close gripper
            else:
                return np.array([self.target_x - hand_x, self.target_y - hand_y, self.target_z - hand_z, 0.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SlidePlateIntoCabinet()
