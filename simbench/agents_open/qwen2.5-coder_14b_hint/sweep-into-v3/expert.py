import numpy as np

class PuckToHoleController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.195
        self.target_opening = 1.0
        self.close_steps = 15
        self.hand_z = 0.06
        self.goal_xy_tolerance = 0.05

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.195
        self.target_opening = 1.0
        self.close_steps = 15
        self.hand_z = 0.06
        self.goal_xy_tolerance = 0.05

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        puck_xyz = obs[4:7]
        goal_xy = obs[36:38]

        if self.phase == 0:  # Open the gripper
            if hand_opening < 0.99:
                return np.array([0, 0, 0, 1])
            else:
                self.phase = 1
                self.steps_in_phase = 0
                self.target_z = puck_xyz[2] + 0.12

        elif self.phase == 1:  # Move hand to puck + 0.12 z
            dx = np.clip(10.0 * (puck_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (puck_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm([dx, dy, dz]) < 0.01:
                self.phase = 2
                self.steps_in_phase = 0
                self.target_z = 0.05
            return np.array([dx, dy, dz, 0])

        elif self.phase == 2:  # Descend to target z
            dx = np.clip(10.0 * (puck_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (puck_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.abs(dz) < 0.01:
                self.phase = 3
                self.steps_in_phase = 0
            return np.array([dx, dy, dz, 0])

        elif self.phase == 3:  # Close the gripper
            if self.steps_in_phase < self.close_steps:
                self.steps_in_phase += 1
                return np.array([0, 0, 0, -1])
            else:
                self.phase = 4
                self.steps_in_phase = 0

        elif self.phase == 4:  # Keep hand z about 0.06
            dx = np.clip(10.0 * (puck_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (puck_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.hand_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm([dx, dy, dz]) < 0.01:
                self.phase = 5
                self.steps_in_phase = 0
            return np.array([dx, dy, dz, 0])

        elif self.phase == 5:  # Move to goal xy
            dx = np.clip(10.0 * (goal_xy[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (goal_xy[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.hand_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm([dx, dy]) < self.goal_xy_tolerance:
                self.phase = 6
                self.steps_in_phase = 0
                self.target_z = 0.02
            return np.array([dx, dy, dz, 0])

        elif self.phase == 6:  # Move hand to goal + 0.02 z
            dx = np.clip(10.0 * (goal_xy[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (goal_xy[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm([dx, dy, dz]) < 0.01:
                self.phase = 7
            return np.array([dx, dy, dz, 0])

        elif self.phase == 7:  # Stay closed
            return np.array([0, 0, 0, 0])

def make(task):
    return PuckToHoleController()
