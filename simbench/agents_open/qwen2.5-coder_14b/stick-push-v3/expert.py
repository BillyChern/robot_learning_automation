import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.stage = 0  # 0: move to stick, 1: pick up stick, 2: move to thermos, 3: push thermos to goal
            self.stick_picked_up = False
            self.thermos_moved = False

        def reset(self):
            self.stage = 0
            self.stick_picked_up = False
            self.thermos_moved = False

        def act(self, obs):
            hand_pos = obs[:3]
            hand_opening = obs[3]
            stick_pos = obs[4:7]
            thermos_pos = obs[11:14]
            goal_pos = obs[36:39]

            if self.stage == 0:  # Move to stick
                action = np.clip(10.0 * (stick_pos - hand_pos), -1, 1)
                if np.linalg.norm(hand_pos - stick_pos) < 0.05:
                    self.stage = 1
                return np.array([action[0], action[1], action[2], -1])  # Close gripper

            elif self.stage == 1:  # Pick up stick
                if hand_opening < 0.1:
                    self.stick_picked_up = True
                    self.stage = 2
                return np.array([0, 0, 0, -1])  # Continue closing gripper

            elif self.stage == 2:  # Move to thermos
                if self.stick_picked_up:
                    action = np.clip(10.0 * (thermos_pos - hand_pos), -1, 1)
                    if np.linalg.norm(hand_pos - thermos_pos) < 0.05:
                        self.stage = 3
                    return np.array([action[0], action[1], action[2], 1])  # Open gripper
                else:
                    return np.array([0, 0, 0, 1])  # Open gripper

            elif self.stage == 3:  # Push thermos to goal
                action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
                if np.linalg.norm(hand_pos - goal_pos) < 0.05:
                    self.stage = 0  # Reset to initial stage
                return np.array([action[0], action[1], action[2], 1])  # Open gripper

    return Controller()
