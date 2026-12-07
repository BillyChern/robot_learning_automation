import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.grasp_threshold = 0.01
            self.place_threshold = 0.01
            self.close_threshold = 0.01
            self.close_effort = 0.5
            self.place_effort = 0.1
            self.close_speed = 0.1
            self.place_speed = 0.05
            self.close_steps = int(self.close_threshold / self.close_speed)
            self.place_steps = int(self.place_threshold / self.place_speed)
            self.close_count = 0
            self.place_count = 0
            self.grasped = False
            self.placing = False

        def reset(self):
            self.grasped = False
            self.placing = False
            self.close_count = 0
            self.place_count = 0
            return np.array([0.0, 0.0, 0.0, 0.0])

        def act(self, obs):
            hand_xyz = obs[:3]
            goal_xyz = obs[36:39]
            object1_xyz = obs[4:7]
            object2_xyz = obs[11:14]

            if not self.grasped:
                # Move towards the button
                action = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                if np.linalg.norm(goal_xyz - hand_xyz) < self.grasp_threshold:
                    self.grasped = True
                    self.close_count = 0
                    self.place_count = 0
            elif not self.placing:
                # Grasp the button
                action = np.array([0.0, 0.0, 0.0, self.close_effort])
                self.close_count += 1
                if self.close_count >= self.close_steps:
                    self.placing = True
                    self.close_count = 0
            else:
                # Place the button
                action = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                self.place_count += 1
                if self.place_count >= self.place_steps:
                    self.grasped = False
                    self.placing = False
                    self.close_count = 0
                    self.place_count = 0

            return action

    return Controller()
