import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.step = 0
            self.target_z = 0.075  # Target z-coordinate for pressing the handle
            self.align_step = 100  # Number of steps to align with the handle

        def reset(self):
            self.step = 0

        def act(self, obs):
            hand_xyz = obs[:3]
            object1_xyz = obs[4:7]
            goal_xyz = obs[36:39]

            # Calculate the direction vector from the hand to the goal
            direction = goal_xyz - hand_xyz

            # Calculate the distance to the target z-coordinate
            distance_to_target_z = self.target_z - hand_xyz[2]

            if self.step < self.align_step:
                # Align with the handle's orientation
                action_dx = np.clip(10.0 * direction[0], -1, 1)
                action_dy = np.clip(10.0 * direction[1], -1, 1)
                action_dz = 0.0  # Do not move in z-axis during alignment
                action_finger_effort = 0.0  # Keep the gripper open
            else:
                # Move towards the goal and press the handle
                action_dx = np.clip(10.0 * direction[0], -1, 1)
                action_dy = np.clip(10.0 * direction[1], -1, 1)
                action_dz = np.clip(10.0 * distance_to_target_z, -1, 1)

                # Close the gripper if we are close to the target z-coordinate
                if abs(distance_to_target_z) < 0.01:
                    action_finger_effort = -1.0  # Close the gripper
                else:
                    action_finger_effort = 0.0  # Keep the gripper open

            self.step += 1
            return np.array([action_dx, action_dy, action_dz, action_finger_effort])

    return Controller()
