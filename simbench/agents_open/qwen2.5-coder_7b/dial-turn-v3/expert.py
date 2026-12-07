import numpy as np

class DialRotator:
    def __init__(self):
        self.target_rotation = 0.0
        self.rotation_speed = 0.01
        self.close_loop_threshold = 0.01

    def reset(self):
        self.target_rotation = 0.0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[:3]
        object1_x, object1_y, object1_z = obs[4:7]
        goal_x, goal_y, goal_z = obs[36:]

        # Calculate the current rotation angle based on the object's position
        current_rotation = np.arctan2(object1_y - goal_y, object1_x - goal_x)

        # Calculate the error between the current rotation and the target rotation
        rotation_error = current_rotation - self.target_rotation

        # Adjust the target rotation to the goal rotation
        if abs(rotation_error) > self.close_loop_threshold:
            self.target_rotation = current_rotation

        # Calculate the action to rotate the dial
        dx = np.clip(self.rotation_speed * np.cos(self.target_rotation), -1, 1)
        dy = np.clip(self.rotation_speed * np.sin(self.target_rotation), -1, 1)
        dz = 0.0
        effort = 1.0

        return np.array([dx, dy, dz, effort])

def make(task):
    return DialRotator()
