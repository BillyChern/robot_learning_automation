import numpy as np

class PuckPickPlaceController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_height = 0.12
        self.lift_height = 0.25
        self.drop_height = 0.10
        self.close_steps = 15
        self.open_steps = 10
        self.goal_xy = np.array([0.12, 0.7])
        self.goal_z = 0.0
        self.puck_z = 0.03
        self.puck_lifted = False

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.puck_lifted = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        puck_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        action = np.zeros(4)

        if self.phase == 0:  # Open gripper
            if hand_opening < 0.99:
                action[3] = -1.0
            else:
                self.phase = 1
                self.steps_in_phase = 0

        elif self.phase == 1:  # Move hand to puck + 0.12 z
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], self.target_height])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 2
                self.steps_in_phase = 0

        elif self.phase == 2:  # Descend to puck z - 0.01
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], puck_xyz[2] - 0.01])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 3
                self.steps_in_phase = 0

        elif self.phase == 3:  # Close gripper
            if hand_opening > 0.01:
                action[3] = 1.0
            self.steps_in_phase += 1
            if self.steps_in_phase >= self.close_steps:
                self.phase = 4
                self.steps_in_phase = 0

        elif self.phase == 4:  # Lift to z 0.25
            target_xyz = np.array([puck_xyz[0], puck_xyz[1], self.lift_height])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 5
                self.steps_in_phase = 0

        elif self.phase == 5:  # Move to goal xy at z 0.25
            target_xyz = np.array([self.goal_xy[0], self.goal_xy[1], self.lift_height])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz[:2] - hand_xyz[:2]) < 0.01:
                self.phase = 6
                self.steps_in_phase = 0

        elif self.phase == 6:  # Descend to z 0.10
            target_xyz = np.array([self.goal_xy[0], self.goal_xy[1], self.drop_height])
            action[:3] = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase = 7
                self.steps_in_phase = 0

        elif self.phase == 7:  # Open gripper
            if hand_opening < 0.99:
                action[3] = -1.0
            self.steps_in_phase += 1
            if self.steps_in_phase >= self.open_steps:
                self.phase = 8
                self.steps_in_phase = 0

        elif self.phase == 8:  # Wait
            action[3] = 0.0

        return action

def make(task):
    return PuckPickPlaceController()
