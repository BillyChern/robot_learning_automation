import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.target_handle_pos = None
            self.target_handle_quat = None
            self.target_gripper_pos = None
            self.target_gripper_opening = None
            self.step_count = 0

        def reset(self, obs):
            self.step_count = 0
            self.target_handle_pos = obs[4:7]
            self.target_handle_quat = obs[7:11]
            self.target_gripper_pos = obs[0:3]
            self.target_gripper_opening = obs[3]
            return np.array([0.0, 0.0, 0.0, 0.0])

        def act(self, obs):
            self.step_count += 1
            current_handle_pos = obs[4:7]
            current_gripper_pos = obs[0:3]
            current_gripper_opening = obs[3]

            # Calculate the direction to move the gripper towards the handle
            handle_to_gripper = np.array(self.target_handle_pos) - np.array(current_gripper_pos)
            handle_to_gripper_norm = np.linalg.norm(handle_to_gripper)
            if handle_to_gripper_norm > 0:
                move_direction = handle_to_gripper / handle_to_gripper_norm
            else:
                move_direction = np.array([0.0, 0.0, 0.0])

            # Calculate the action
            action = np.clip(10.0 * move_direction, -1, 1)
            action[3] = 0.0  # No finger effort

            # Close the gripper if it's not already closed
            if current_gripper_opening > 0.5:
                action[3] = -1.0

            # Open the gripper if it's already closed and we've moved close enough
            if current_gripper_opening < 0.5 and handle_to_gripper_norm < 0.01:
                action[3] = 1.0

            # If we've moved close enough to the handle, open the gripper
            if handle_to_gripper_norm < 0.01:
                action[3] = 1.0

            # If we've been trying for too long, reset and try again
            if self.step_count > 500:
                return self.reset(obs)

            return action

    return Controller()
