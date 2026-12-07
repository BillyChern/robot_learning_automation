import numpy as np

class SawyerController:
    def __init__(self):
        self.grasp_threshold = 0.01
        self.place_threshold = 0.01
        self.grasp_effort = 0.5
        self.place_effort = -0.5
        self.move_speed = 0.1
        self.grasp_step = 0
        self.place_step = 0

    def reset(self):
        self.grasp_step = 0
        self.place_step = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.grasp_step == 0:
            # Move to the object
            action = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(action) < self.move_speed:
                self.grasp_step = 1
                action = np.array([0, 0, 0, self.grasp_effort])
            return action

        if self.grasp_step == 1:
            # Grasp the object
            if np.linalg.norm(obs[3] - 1.0) < self.grasp_threshold:
                self.grasp_step = 2
                action = np.array([0, 0, 0, self.grasp_effort])
            else:
                action = np.array([0, 0, 0, self.grasp_effort])
            return action

        if self.place_step == 0:
            # Move to the goal
            action = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(action) < self.move_speed:
                self.place_step = 1
                action = np.array([0, 0, 0, self.place_effort])
            return action

        if self.place_step == 1:
            # Place the object
            if np.linalg.norm(obs[3] - 1.0) > self.place_threshold:
                self.place_step = 0
                action = np.array([0, 0, 0, self.place_effort])
            else:
                action = np.array([0, 0, 0, self.place_effort])
            return action

        return np.array([0, 0, 0, 0])

def make(task):
    return SawyerController()
