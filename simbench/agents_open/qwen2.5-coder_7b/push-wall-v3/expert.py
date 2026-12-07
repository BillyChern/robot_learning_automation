import numpy as np

class SawyerController:
    def __init__(self):
        self.goal_reached = False
        self.pushed_puck = False
        self.grasped_puck = False
        self.grasp_threshold = 0.01
        self.push_threshold = 0.01
        self.grasp_effort = 0.5
        self.push_effort = 0.5
        self.grasp_duration = 50
        self.push_duration = 50

    def reset(self):
        self.goal_reached = False
        self.pushed_puck = False
        self.grasped_puck = False
        self.grasp_duration = 50
        self.push_duration = 50
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.goal_reached:
            # Move towards the goal
            dx = np.clip(10.0 * (goal_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (goal_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (goal_xyz[2] - hand_xyz[2]), -1, 1)
            return np.array([dx, dy, dz, 0.0])

        if not self.grasped_puck:
            # Grasp the puck
            if np.linalg.norm(hand_xyz - object1_xyz) < self.grasp_threshold:
                return np.array([0.0, 0.0, 0.0, self.grasp_effort])
            else:
                dx = np.clip(10.0 * (object1_xyz[0] - hand_xyz[0]), -1, 1)
                dy = np.clip(10.0 * (object1_xyz[1] - hand_xyz[1]), -1, 1)
                dz = np.clip(10.0 * (object1_xyz[2] - hand_xyz[2]), -1, 1)
                return np.array([dx, dy, dz, 0.0])

        if not self.pushed_puck:
            # Push the puck
            if self.grasp_duration > 0:
                self.grasp_duration -= 1
                return np.array([0.0, 0.0, 0.0, self.grasp_effort])
            else:
                if np.linalg.norm(hand_xyz - object1_xyz) < self.push_threshold:
                    return np.array([0.0, 0.0, 0.0, -self.push_effort])
                else:
                    dx = np.clip(10.0 * (object1_xyz[0] - hand_xyz[0]), -1, 1)
                    dy = np.clip(10.0 * (object1_xyz[1] - hand_xyz[1]), -1, 1)
                    dz = np.clip(10.0 * (object1_xyz[2] - hand_xyz[2]), -1, 1)
                    return np.array([dx, dy, dz, 0.0])

        # If we reach here, we have successfully pushed the puck to the goal
        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerController()
