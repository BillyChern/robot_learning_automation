import numpy as np

class FaucetController:
    def __init__(self):
        self.target_position = None
        self.target_orientation = None
        self.gripper_open = True
        self.step_count = 0

    def reset(self):
        self.target_position = None
        self.target_orientation = None
        self.gripper_open = True
        self.step_count = 0

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        object1_quaternion = obs[7:11]
        goal_position = obs[36:39]

        if self.target_position is None:
            self.target_position = goal_position
            self.target_orientation = np.array([0, 0, 0, 1])  # Assuming the handle is aligned with the z-axis

        # Move the hand towards the target position
        position_error = self.target_position - hand_position
        position_action = np.clip(10.0 * position_error, -1, 1)

        # Open the gripper if it's not already open
        if self.gripper_open:
            finger_effort = -1.0
        else:
            finger_effort = 0.0

        # Close the gripper after reaching the target position
        if np.linalg.norm(position_error) < 0.01 and self.gripper_open:
            self.gripper_open = False
            finger_effort = 1.0

        # Limit the number of steps to prevent infinite loops
        self.step_count += 1
        if self.step_count > 500:
            self.reset()

        return np.array([position_action[0], position_action[1], position_action[2], finger_effort])

def make(task):
    return FaucetController()
