import numpy as np

class SawyerPickAndPlaceController:
    def __init__(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        self.lift_height = 0.25
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        self.lift_height = 0.25
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        puck_x, puck_y, puck_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move to puck + 0.12 z
            dx = np.clip(10.0 * (puck_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (puck_y - hand_y), -1, 1)
            dz = np.clip(10.0 * (puck_z + 0.12 - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 1
            return np.array([dx, dy, dz, effort])

        elif self.phase == 1:
            # Descend to puck z - 0.01
            dz = np.clip(10.0 * (puck_z - 0.01 - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 2
            return np.array([0.0, 0.0, dz, effort])

        elif self.phase == 2:
            # Close gripper
            effort = 1.0
            self.grasp_count += 1
            if self.grasp_count >= self.grasp_steps:
                self.phase = 3
            return np.array([0.0, 0.0, 0.0, effort])

        elif self.phase == 3:
            # Lift to z 0.25
            dz = np.clip(10.0 * (self.lift_height - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 4
            return np.array([0.0, 0.0, dz, effort])

        elif self.phase == 4:
            # Move to goal xy at z 0.25
            dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
            dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
            dz = 0.0
            effort = 0.0
            if abs(dx) < 0.01 and abs(dy) < 0.01:
                self.phase = 5
            return np.array([dx, dy, dz, effort])

        elif self.phase == 5:
            # Descend to z 0.10
            dz = np.clip(10.0 * (0.10 - hand_z), -1, 1)
            effort = 0.0
            if abs(dz) < 0.01:
                self.phase = 6
            return np.array([0.0, 0.0, dz, effort])

        elif self.phase == 6:
            # Open gripper
            effort = -1.0
            if abs(puck_x - goal_x) < 0.05 and abs(puck_y - goal_y) < 0.05 and abs(puck_z - 0.10) < 0.01:
                self.goal_reached = True
            if self.goal_reached:
                self.phase = 7
            return np.array([0.0, 0.0, 0.0, effort])

        elif self.phase == 7:
            # Wait
            return np.array([0.0, 0.0, 0.0, 0.0])

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerPickAndPlaceController()
