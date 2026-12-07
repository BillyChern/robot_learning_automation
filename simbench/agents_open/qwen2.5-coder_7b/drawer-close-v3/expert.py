import numpy as np

class DrawerPushController:
    def __init__(self):
        self.target_distance = 0.05
        self.close_threshold = 0.01
        self.open_threshold = 0.01
        self.close_speed = 0.1
        self.open_speed = 0.1
        self.move_speed = 0.05
        self.grasp_threshold = 0.01
        self.grasp_speed = 0.1
        self.release_speed = 0.1
        self.grasp_position = np.array([0.005, 0.601, 0.195])
        self.goal_position = np.array([0.009, 0.74, 0.09])
        self.object_position = np.array([0.009, 0.58, 0.14])
        self.object_grasped = False

    def reset(self):
        self.object_position = np.array([0.009, 0.58, 0.14])
        self.object_grasped = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[:3]
        hand_open = obs[3]
        object_pos = obs[4:7]
        goal_pos = obs[36:39]

        if not self.object_grasped:
            # Move towards the object
            direction = (self.object_position - hand_pos) / np.linalg.norm(self.object_position - hand_pos)
            action = np.clip(direction * self.move_speed, -1, 1)
            if np.linalg.norm(self.object_position - hand_pos) < self.grasp_threshold:
                action = np.array([0.0, 0.0, 0.0, self.grasp_speed])
                self.object_grasped = True
        else:
            # Move towards the goal
            direction = (self.goal_pos - hand_pos) / np.linalg.norm(self.goal_pos - hand_pos)
            action = np.clip(direction * self.move_speed, -1, 1)
            if np.linalg.norm(self.goal_pos - hand_pos) < self.close_threshold:
                action = np.array([0.0, 0.0, 0.0, -self.close_speed])

        return action

def make(task):
    return DrawerPushController()
