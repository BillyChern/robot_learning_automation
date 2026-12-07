import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.goal = None
            self.puck_grasped = False
            self.grasp_threshold = 0.01
            self.move_threshold = 0.01
            self.grasp_effort = 0.5
            self.move_effort = 0.1

        def reset(self):
            self.goal = task.goal
            self.puck_grasped = False

        def act(self, obs):
            hand_xyz = obs[:3]
            puck_xyz = obs[4:7]
            puck_quat = obs[7:11]
            goal_xyz = obs[36:39]

            if not self.puck_grasped:
                # Move towards the puck
                action = np.clip(10.0 * (puck_xyz - hand_xyz), -1, 1)
                if np.linalg.norm(puck_xyz - hand_xyz) < self.grasp_threshold:
                    action[:3] = 0
                    action[3] = self.grasp_effort
                    self.puck_grasped = True
            else:
                # Move towards the goal
                action = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
                if np.linalg.norm(goal_xyz - hand_xyz) < self.move_threshold:
                    action[:3] = 0
                    action[3] = -self.grasp_effort

            return action

    return Controller()
