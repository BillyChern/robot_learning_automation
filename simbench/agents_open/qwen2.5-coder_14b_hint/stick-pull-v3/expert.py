import numpy as np

class StickAndThermosController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.stick_grasped = False
        self.stick_lifted = False
        self.stick_inserted = False
        self.thermos_moved = False

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.stick_grasped = False
        self.stick_lifted = False
        self.stick_inserted = False
        self.thermos_moved = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        stick_pos = obs[4:7]
        thermos_pos = obs[11:14]
        goal_pos = obs[36:39]

        action = np.zeros(4)

        if self.phase == 0:  # Grasp the stick
            if hand_opening > 0.5:
                action[3] = -1.0  # Close the gripper
            else:
                action[:3] = np.clip(10.0 * (stick_pos - hand_pos), -1, 1)
                if np.linalg.norm(stick_pos - hand_pos) < 0.01:
                    self.phase = 1
                    self.steps_in_phase = 0

        elif self.phase == 1:  # Lift the stick
            if hand_pos[2] < 0.15:
                action[2] = 1.0
            else:
                self.phase = 2
                self.steps_in_phase = 0

        elif self.phase == 2:  # Insert the stick into the thermos handle
            if not self.stick_inserted:
                action[:3] = np.clip(10.0 * (thermos_pos - hand_pos), -1, 1)
                if np.linalg.norm(thermos_pos - hand_pos) < 0.01:
                    self.stick_inserted = True
            else:
                self.phase = 3
                self.steps_in_phase = 0

        elif self.phase == 3:  # Move the thermos to the goal
            action[:3] = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
            if np.linalg.norm(goal_pos - hand_pos) < 0.12:
                self.phase = 4

        return action

def make(task):
    return StickAndThermosController()
