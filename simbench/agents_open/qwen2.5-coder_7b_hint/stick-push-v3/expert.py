import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        self.lift_height = 0.15
        self.push_threshold = 0.12

    def reset(self):
        self.phase = 0
        self.grasp_count = 0
        return np.zeros(4)

    def act(self, obs):
        hand = obs[:3]
        object1 = obs[4:7]
        object2 = obs[11:14]
        goal = obs[36:39]

        if self.phase == 0:  # Grasp the stick
            if self.grasp_count < self.grasp_steps:
                # Move down and close
                return np.array([0, 0, -0.02, -0.1])  # Move down, close gripper
                self.grasp_count += 1
            else:
                self.phase = 1
                self.grasp_count = 0

        elif self.phase == 1:  # Lift to thermos height
            if hand[2] < self.lift_height:
                # Move up
                return np.array([0, 0, 0.02, 0])  # Move up
            else:
                self.phase = 2

        elif self.phase == 2:  # Move stick to thermos
            stick_end = object1 + np.array([0.15, 0, 0])  # End of stick
            thermos_point = object2
            dx = stick_end[0] - thermos_point[0]
            dy = stick_end[1] - thermos_point[1]
            dz = stick_end[2] - thermos_point[2]
            return np.array([dx, dy, dz, 0])  # Move stick to thermos

        elif self.phase == 3:  # Push thermos
            dx = goal[0] - thermos_point[0]
            dy = goal[1] - thermos_point[1]
            dz = goal[2] - thermos_point[2]
            return np.array([dx, dy, dz, 0])  # Push thermos toward goal

        return np.zeros(4)

def make(task):
    return SawyerController()
