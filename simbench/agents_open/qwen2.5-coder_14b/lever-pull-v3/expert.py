import numpy as np

class LeverPullController:
    def __init__(self):
        self.target_height = 0.45
        self.gripper_open = True
        self.step_count = 0

    def reset(self):
        self.gripper_open = True
        self.step_count = 0

    def act(self, obs):
        self.step_count += 1

        # Extract relevant information from observation
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction vector to the target
        direction = np.array([object1_xyz[0] - hand_xyz[0], goal_xyz[1] - hand_xyz[1], self.target_height - hand_xyz[2]])

        # Normalize the direction vector
        direction = direction / np.linalg.norm(direction)

        # Calculate the action
        action = 10.0 * direction
        action = np.clip(action, -1, 1)

        # Control the gripper
        if self.gripper_open and hand_opening > 0.9:
            action = np.append(action, -1.0)  # Close the gripper
            self.gripper_open = False
        elif not self.gripper_open and hand_opening < 0.1:
            action = np.append(action, 0.0)  # Stop closing the gripper
        else:
            action = np.append(action, 0.0)  # Maintain current gripper state

        return action

def make(task):
    return LeverPullController()
