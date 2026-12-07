import numpy as np

class SawyerController:
    def __init__(self):
        self.grasp_threshold = 0.01
        self.pickup_threshold = 0.05
        self.place_threshold = 0.05
        self.move_speed = 0.1
        self.pickup_position = np.array([0.0, 0.6, 0.02])
        self.place_position = np.array([0.388, 0.529, 0.02])

    def reset(self):
        self.state = 'idle'
        self.pickup_done = False
        self.place_done = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.pickup_done:
            if np.linalg.norm(hand_xyz - object1_xyz) < self.pickup_threshold:
                self.state = 'grasp'
            else:
                action = np.clip(10.0 * (self.pickup_position - hand_xyz), -1, 1)
                return action

        if self.state == 'grasp':
            if np.linalg.norm(hand_xyz - object1_xyz) < self.grasp_threshold:
                self.state = 'lift'
                action = np.array([0.0, 0.0, 0.1, 1.0])  # Close gripper
                return action
            else:
                action = np.clip(10.0 * (self.pickup_position - hand_xyz), -1, 1)
                return action

        if self.state == 'lift':
            if np.linalg.norm(hand_xyz - self.pickup_position) < self.grasp_threshold:
                self.state = 'move_to_place'
                action = np.clip(10.0 * (self.place_position - hand_xyz), -1, 1)
                return action
            else:
                action = np.array([0.0, 0.0, 0.1, 1.0])  # Close gripper
                return action

        if self.state == 'move_to_place':
            if np.linalg.norm(hand_xyz - self.place_position) < self.place_threshold:
                self.state = 'place'
                action = np.array([0.0, 0.0, 0.1, -1.0])  # Open gripper
                return action
            else:
                action = np.clip(10.0 * (self.place_position - hand_xyz), -1, 1)
                return action

        if self.state == 'place':
            if np.linalg.norm(hand_xyz - self.place_position) < self.place_threshold:
                self.state = 'idle'
                self.pickup_done = True
                self.place_done = True
                return np.array([0.0, 0.0, 0.0, 0.0])
            else:
                action = np.array([0.0, 0.0, 0.1, -1.0])  # Open gripper
                return action

        return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerController()
