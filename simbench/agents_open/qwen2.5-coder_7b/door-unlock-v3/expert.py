import numpy as np

class DoorUnlockController:
    def __init__(self):
        self.target_rotation = np.array([0.017, 0.643, 0.211])
        self.gripper_opening = 1.0
        self.close_threshold = 0.01
        self.open_threshold = 0.01
        self.grasp_threshold = 0.01
        self.release_threshold = 0.01
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.grasp_effort = 0.5
        self.release_effort = -0.5
        self.grasp_duration = 50
        self.release_duration = 50
        self.close_duration = 50
        self.open_duration = 50
        self.grasp_count = 0
        self.release_count = 0
        self.close_count = 0
        self.open_count = 0
        self.grasp_done = False
        self.release_done = False
        self.close_done = False
        self.open_done = False

    def reset(self):
        self.target_rotation = np.array([0.017, 0.643, 0.211])
        self.gripper_opening = 1.0
        self.grasp_count = 0
        self.release_count = 0
        self.close_count = 0
        self.open_count = 0
        self.grasp_done = False
        self.release_done = False
        self.close_done = False
        self.open_done = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        object1_quat = obs[7:11]
        goal_xyz = obs[36:39]

        action = np.zeros(4)

        if not self.grasp_done:
            if np.linalg.norm(hand_xyz - object1_xyz) < self.grasp_threshold:
                action[0] = 0.0
                action[1] = 0.0
                action[2] = 0.0
                action[3] = self.grasp_effort
                self.grasp_count += 1
                if self.grasp_count >= self.grasp_duration:
                    self.grasp_done = True
            else:
                action[0] = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)[0]
                action[1] = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)[1]
                action[2] = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)[2]
                action[3] = 0.0

        elif not self.release_done:
            if np.linalg.norm(hand_xyz - object1_xyz) > self.release_threshold:
                action[0] = 0.0
                action[1] = 0.0
                action[2] = 0.0
                action[3] = self.release_effort
                self.release_count += 1
                if self.release_count >= self.release_duration:
                    self.release_done = True
            else:
                action[0] = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)[0]
                action[1] = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)[1]
                action[2] = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)[2]
                action[3] = 0.0

        elif not self.close_done:
            if np.linalg.norm(hand_xyz - goal_xyz) < self.close_threshold:
                action[0] = 0.0
                action[1] = 0.0
                action[2] = 0.0
                action[3] = self.close_effort
                self.close_count += 1
                if self.close_count >= self.close_duration:
                    self.close_done = True
            else:
                action[0] = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)[0]
                action[1] = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)[1]
                action[2] = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)[2]
                action[3] = 0.0

        elif not self.open_done:
            if np.linalg.norm(hand_xyz - goal_xyz) > self.open_threshold:
                action[0] = 0.0
                action[1] = 0.0
                action[2] = 0.0
                action[3] = self.open_effort
                self.open_count += 1
                if self.open_count >= self.open_duration:
                    self.open_done = True
            else:
                action[0] = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)[0]
                action[1] = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)[1]
                action[2] = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)[2]
                action[3] = 0.0

        return action

def make(task):
    return DoorUnlockController()
