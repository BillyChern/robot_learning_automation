import numpy as np

class ButtonPressController:
    def __init__(self):
        self.target_distance = 0.05
        self.close_distance = 0.01
        self.open_gripper = 1.0
        self.close_gripper = -1.0
        self.move_speed = 0.1
        self.close_speed = 0.05
        self.open_speed = 0.05
        self.grasp_threshold = 0.01
        self.button_threshold = 0.01
        self.grasp_position = np.array([0.004, 0.771, 0.115])
        self.button_position = np.array([0.004, 0.771, 0.115])
        self.grasp_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self.button_quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        self.grasp_object = False
        self.button_pressed = False

    def reset(self):
        self.grasp_object = False
        self.button_pressed = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        object1_quaternion = obs[7:11]
        goal_xyz = obs[36:39]

        if not self.grasp_object:
            # Move to the grasp position
            action = np.clip(10.0 * (self.grasp_position - hand_xyz), -1, 1)
            if np.linalg.norm(action) < self.close_distance:
                self.grasp_object = True
                action = np.array([0.0, 0.0, 0.0, self.close_gripper])
        else:
            # Grasp the object
            if hand_opening > self.grasp_threshold:
                action = np.array([0.0, 0.0, 0.0, self.close_gripper])
            else:
                # Move to the button position
                action = np.clip(10.0 * (self.button_position - hand_xyz), -1, 1)
                if np.linalg.norm(action) < self.close_distance:
                    self.button_pressed = True
                    action = np.array([0.0, 0.0, 0.0, self.close_gripper])

        return action

def make(task):
    return ButtonPressController()
