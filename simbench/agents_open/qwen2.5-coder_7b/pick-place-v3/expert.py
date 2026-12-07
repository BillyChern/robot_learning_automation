import numpy as np

class SawyerPickAndHoldController:
    def __init__(self):
        self.grasp_threshold = 0.01
        self.hold_threshold = 0.01
        self.pick_distance = 0.1
        self.hold_distance = 0.05
        self.goal_tolerance = 0.01
        self.grasp_effort = 0.5
        self.hold_effort = 0.3
        self.pick_state = 0
        self.hold_state = 0

    def reset(self):
        self.pick_state = 0
        self.hold_state = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.pick_state == 0:
            # Move towards the object
            action = np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(object1_xyz - hand_xyz) < self.pick_distance:
                self.pick_state = 1
                action = np.array([0.0, 0.0, 0.0, self.grasp_effort])
        elif self.pick_state == 1:
            # Close the gripper
            action = np.array([0.0, 0.0, 0.0, self.grasp_effort])
            if obs[3] < self.grasp_threshold:
                self.pick_state = 2
        elif self.hold_state == 0:
            # Move towards the goal
            action = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(goal_xyz - hand_xyz) < self.hold_distance:
                self.hold_state = 1
                action = np.array([0.0, 0.0, 0.0, self.hold_effort])
        elif self.hold_state == 1:
            # Hold the object at the goal
            action = np.array([0.0, 0.0, 0.0, self.hold_effort])
            if np.linalg.norm(goal_xyz - hand_xyz) < self.goal_tolerance:
                action = np.array([0.0, 0.0, 0.0, 0.0])

        return action

def make(task):
    return SawyerPickAndHoldController()
