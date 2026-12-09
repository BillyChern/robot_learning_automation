import numpy as np

class SawyerPickupController:
    def __init__(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0

    def reset(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        return np.array([0.0, 0.0, 0.0, -1.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        puck_x, puck_y, puck_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move above the puck
            if hand_z < puck_z + 0.12:
                return np.array([0.0, 0.0, 0.1, -1.0])
            else:
                self.phase = 1

        if self.phase == 1:
            # Descend onto the puck
            if hand_z > puck_z + 0.05:
                return np.array([0.0, 0.0, -0.1, -1.0])
            else:
                self.phase = 2

        if self.phase == 2:
            # Close the gripper
            if self.grasp_count < self.grasp_steps:
                return np.array([0.0, 0.0, 0.0, 1.0])
                self.grasp_count += 1
            else:
                self.phase = 3

        if self.phase == 3:
            # Keep closing the gripper
            return np.array([0.0, 0.0, 0.0, 1.0])

        if self.phase == 4:
            # Lift to z 0.2
            if hand_z < 0.2:
                return np.array([0.0, 0.0, 0.1, -1.0])
            else:
                self.phase = 5

        if self.phase == 5:
            # Move to the goal
            dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (goal_z - hand_z), -1, 1)
            return np.array([dx, dy, dz, -1.0])

        return np.array([0.0, 0.0, 0.0, -1.0])

def make(task):
    return SawyerPickupController()
