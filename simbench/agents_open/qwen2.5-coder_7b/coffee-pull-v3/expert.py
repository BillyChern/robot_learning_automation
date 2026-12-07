import numpy as np

class MugPullController:
    def __init__(self):
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.02
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def reset(self):
        self.grasped = False
        self.grasp_attempt = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.grasped:
            # Move towards the mug
            direction = (object1_xyz - hand_xyz) * self.move_speed
            action = np.clip(direction, -1, 1)
            if np.linalg.norm(direction) < self.close_threshold:
                self.grasp_attempt += 1
                if self.grasp_attempt > 10:
                    self.grasped = True
                    action = np.array([0, 0, 0, self.close_effort])
        else:
            # Move towards the goal
            direction = (goal_xyz - hand_xyz) * self.move_speed
            action = np.clip(direction, -1, 1)
            if np.linalg.norm(direction) < self.close_threshold:
                action = np.array([0, 0, 0, self.open_effort])

        return action

def make(task):
    return MugPullController()
