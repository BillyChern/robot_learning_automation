import numpy as np

class PuckPushController:
    def __init__(self):
        self.target_height = 0.019
        self.gripper_closed = False
        self.push_start = False
        self.push_distance = 0.1  # Distance to push the puck

    def reset(self):
        self.gripper_closed = False
        self.push_start = False

    def act(self, obs):
        hand_pos = obs[:3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Move the gripper to the object's height
        if not self.gripper_closed:
            action = np.array([0, 0, self.target_height - hand_pos[2], -1])
            if np.isclose(hand_pos[2], self.target_height, atol=0.001):
                self.gripper_closed = True
            return action

        # Move the gripper to the object
        if not self.push_start:
            action = np.array([object1_pos[0] - hand_pos[0], object1_pos[1] - hand_pos[1], 0, 1])
            if np.linalg.norm(hand_pos[:2] - object1_pos[:2]) < 0.01:
                self.push_start = True
            return action

        # Push the puck
        push_direction = np.array([goal_pos[0] - object1_pos[0], goal_pos[1] - object1_pos[1], 0])
        push_direction = push_direction / np.linalg.norm(push_direction)
        push_distance = self.push_distance * push_direction

        action = np.array([push_distance[0], push_distance[1], 0, 1])
        return action

def make(task):
    return PuckPushController()
