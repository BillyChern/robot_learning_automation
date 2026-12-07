import numpy as np

class ButtonPressController:
    def __init__(self):
        self.target_position = None
        self.target_reached = False
        self.grasp_distance_threshold = 0.02
        self.close_gripper_threshold = 0.01
        self.gripper_closed = False

    def reset(self):
        self.target_reached = False
        self.gripper_closed = False

    def act(self, obs):
        hand_position = obs[:3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        if not self.target_reached:
            # Move towards the object
            direction = goal_position - hand_position
            action = np.clip(10.0 * direction, -1, 1)
            if np.linalg.norm(direction) < self.grasp_distance_threshold:
                self.target_reached = True
            return np.append(action, 0)  # Ensure the action is of size 4

        if not self.gripper_closed:
            # Close the gripper
            if np.linalg.norm(hand_position - object1_position) < self.close_gripper_threshold:
                self.gripper_closed = True
            return np.array([0, 0, 0, 1])

        # If the gripper is closed, move upwards slightly
        return np.array([0, 0, 0.1, 0])

def make(task):
    return ButtonPressController()
