import numpy as np

class ButtonPusher:
    def __init__(self):
        self.target_distance = 0.05
        self.target_angle = 0.05
        self.grasp_threshold = 0.01
        self.close_threshold = 0.02
        self.open_threshold = 0.01
        self.grasp_effort = 0.5
        self.close_effort = 1.0
        self.open_effort = -1.0
        self.move_effort = 0.1
        self.move_speed = 0.1
        self.move_threshold = 0.01
        self.move_steps = 50
        self.move_count = 0

    def reset(self):
        self.move_count = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Check if the object is within reach
        distance_to_object = np.linalg.norm(hand_xyz - object1_xyz)
        if distance_to_object < self.target_distance:
            # Check if the object is close enough to grasp
            if hand_opening < self.grasp_threshold:
                # Grasp the object
                return np.array([0, 0, 0, self.grasp_effort])
            else:
                # Move the gripper closer to the object
                direction = (object1_xyz - hand_xyz) / distance_to_object
                return np.array(direction * self.move_speed, [0, 0, 0, self.close_effort])
        else:
            # Move the gripper towards the object
            direction = (object1_xyz - hand_xyz) / distance_to_object
            return np.array(direction * self.move_speed, [0, 0, 0, self.close_effort])

        # Check if the button is within reach
        distance_to_button = np.linalg.norm(hand_xyz - goal_xyz)
        if distance_to_button < self.target_distance:
            # Check if the button is close enough to press
            if hand_opening < self.close_threshold:
                # Press the button
                return np.array([0, 0, 0, self.close_effort])
            else:
                # Move the gripper closer to the button
                direction = (goal_xyz - hand_xyz) / distance_to_button
                return np.array(direction * self.move_speed, [0, 0, 0, self.close_effort])
        else:
            # Move the gripper towards the button
            direction = (goal_xyz - hand_xyz) / distance_to_button
            return np.array(direction * self.move_speed, [0, 0, 0, self.close_effort])

def make(task):
    return ButtonPusher()
