import numpy as np

class StickPushController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.goal_reached = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        stick_pos = obs[4:7]
        thermos_pos = obs[11:14]
        goal_pos = obs[36:39]

        action = np.zeros(4)

        if self.phase == 0:  # Grasp the stick at its centre
            if hand_opening > 0.5:
                action[3] = -1  # Close the gripper
            else:
                action[:3] = np.clip(10.0 * (stick_pos - hand_pos), -1, 1)
                if np.linalg.norm(stick_pos - hand_pos) < 0.01:
                    self.phase = 1
                    self.steps = 0

        elif self.phase == 1:  # Lift the stick to hand z about 0.15
            target_hand_pos = np.array([stick_pos[0], stick_pos[1], 0.15])
            action[:3] = np.clip(10.0 * (target_hand_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_hand_pos - hand_pos) < 0.01:
                self.phase = 2
                self.steps = 0

        elif self.phase == 2:  # Move the stick so the stick's +x end is just -x of the thermos at its y
            target_hand_pos = np.array([thermos_pos[0] - 0.1, thermos_pos[1], 0.15])
            action[:3] = np.clip(10.0 * (target_hand_pos - hand_pos), -1, 1)
            if np.linalg.norm(target_hand_pos - hand_pos) < 0.01:
                self.phase = 3
                self.steps = 0

        elif self.phase == 3:  # Push along +x toward goal x keeping y and z
            target_hand_pos = np.array([goal_pos[0], thermos_pos[1], 0.15])
            action[:3] = np.clip(10.0 * (target_hand_pos - hand_pos), -1, 1)
            if np.linalg.norm(thermos_pos[:2] - goal_pos[:2]) < 0.12:
                self.goal_reached = True

        return action

def make(task):
    return StickPushController()
