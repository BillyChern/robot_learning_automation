import numpy as np

class PushBallController:
    def __init__(self):
        self.target_distance = 0.05
        self.close_distance = 0.02
        self.grasp_threshold = 0.01
        self.release_threshold = 0.005
        self.grasp_effort = 0.5
        self.release_effort = -0.5
        self.move_speed = 0.1
        self.close_speed = 0.05
        self.release_speed = 0.05

    def reset(self):
        self.grasped = False
        self.grasp_count = 0
        self.release_count = 0
        self.last_action = np.zeros(4)

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.grasped:
            # Move towards the object
            action = np.clip((object1_xyz - hand_xyz) * self.move_speed, -1, 1)
            if np.linalg.norm(object1_xyz - hand_xyz) < self.grasp_threshold:
                self.grasped = True
                action[3] = self.grasp_effort
                self.grasp_count += 1
        else:
            if self.grasp_count < 10:
                # Hold the object for a few steps
                action = np.zeros(4)
            else:
                # Move towards the goal
                action = np.clip((goal_xyz - hand_xyz) * self.move_speed, -1, 1)
                if np.linalg.norm(goal_xyz - hand_xyz) < self.close_distance:
                    self.grasped = False
                    action[3] = self.release_effort
                    self.release_count += 1

        return action

def make(task):
    return PushBallController()
