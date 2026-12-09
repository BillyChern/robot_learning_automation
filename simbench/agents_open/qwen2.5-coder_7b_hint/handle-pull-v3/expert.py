import numpy as np

class PullHandleUpController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.25
        self.start_pos = np.array([0.005, 0.601, 0.195])
        self.start_gripper = 0.0
        self.object_pos = np.array([0.0, 0.0, 0.0])
        self.goal_pos = np.array([0.0, 0.0, 0.0])
        self.goal_reached = False

    def reset(self, obs):
        self.phase = 0
        self.start_pos = obs[0:3]
        self.start_gripper = obs[3]
        self.object_pos = obs[4:7]
        self.goal_pos = obs[36:39]
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[0:3]
        hand_opening = obs[3]
        object_pos = obs[4:7]
        goal_pos = obs[36:39]

        if not self.goal_reached:
            if self.phase == 0:
                # Move to the start position with a closed gripper
                target_pos = self.start_pos + np.array([0.0, -0.12, -0.02])
                action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
                action[3] = self.start_gripper
                self.phase = 1
            elif self.phase == 1:
                # Lift the gripper to the target z position
                target_pos = np.array([hand_pos[0], hand_pos[1], self.target_z])
                action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
                action[3] = 0.0
                if np.linalg.norm(hand_pos - target_pos) < 0.01:
                    self.phase = 2
            elif self.phase == 2:
                # Move to the goal position
                action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
                action[3] = 0.0
                if np.linalg.norm(hand_pos - goal_pos) < 0.01:
                    self.goal_reached = True
        else:
            # Hold the goal position
            action = np.array([0.0, 0.0, 0.0, 0.0])

        return action

def make(task):
    return PullHandleUpController()
