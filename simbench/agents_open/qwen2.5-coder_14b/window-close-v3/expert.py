import numpy as np

class WindowCloser:
    def __init__(self):
        self.target_position = None
        self.target_distance = None
        self.grasp_distance = 0.05  # Distance to grasp the handle
        self.close_distance = 0.02  # Distance to close the window
        self.close_threshold = 0.01  # Threshold to consider the window closed
        self.close_speed = 0.1  # Speed to close the window
        self.grasp_threshold = 0.01  # Threshold to consider the handle grasped
        self.grasp_speed = 0.1  # Speed to grasp the handle
        self.release_threshold = 0.01  # Threshold to consider the handle released
        self.release_speed = 0.1  # Speed to release the handle
        self.state = 'move_to_handle'
        self.prev_distance = None

    def reset(self):
        self.target_position = None
        self.target_distance = None
        self.state = 'move_to_handle'

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        object1_quaternion = obs[7:11]
        object2_position = obs[11:15]
        object2_quaternion = obs[15:19]
        goal_position = obs[36:39]

        if self.target_position is None:
            self.target_position = goal_position

        if self.state == 'move_to_handle':
            # Move to the handle position
            distance = np.linalg.norm(hand_position - object1_position)
            if distance < self.grasp_distance:
                self.state = 'grasp_handle'
                return np.array([0, 0, 0, 1])  # Close the gripper
            else:
                direction = (object1_position - hand_position) / distance
                return np.clip(10.0 * direction, -1, 1)

        elif self.state == 'grasp_handle':
            # Grasp the handle
            if hand_opening < self.grasp_threshold:
                self.state = 'move_to_close'
                return np.array([0, 0, 0, -1])  # Open the gripper
            else:
                return np.array([0, 0, 0, 1])  # Close the gripper

        elif self.state == 'move_to_close':
            # Move to the target position
            distance = np.linalg.norm(hand_position - self.target_position)
            if distance < self.close_distance:
                self.state = 'close_window'
                return np.array([0, 0, 0, 1])  # Close the gripper
            else:
                direction = (self.target_position - hand_position) / distance
                return np.clip(10.0 * direction, -1, 1)

        elif self.state == 'close_window':
            # Close the window
            distance = np.linalg.norm(hand_position - self.target_position)
            if distance < self.close_threshold:
                self.state = 'release_handle'
                return np.array([0, 0, 0, -1])  # Open the gripper
            else:
                direction = (self.target_position - hand_position) / distance
                return np.clip(10.0 * direction, -1, 1) * self.close_speed

        elif self.state == 'release_handle':
            # Release the handle
            if hand_opening > self.release_threshold:
                self.state = 'done'
                return np.array([0, 0, 0, 0])  # No action
            else:
                return np.array([0, 0, 0, -1])  # Open the gripper

        elif self.state == 'done':
            return np.array([0, 0, 0, 0])  # No action

def make(task):
    return WindowCloser()
