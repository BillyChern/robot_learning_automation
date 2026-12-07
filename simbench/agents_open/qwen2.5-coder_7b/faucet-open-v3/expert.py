import numpy as np

def make(task):
    class Controller:
        def __init__(self):
            self.target_xyz = None
            self.target_quat = None
            self.target_opening = 0.0
            self.step_count = 0

        def reset(self):
            self.target_xyz = None
            self.target_quat = None
            self.target_opening = 0.0
            self.step_count = 0
            return np.array([0.0, 0.0, 0.0, 0.0])

        def act(self, obs):
            if self.step_count == 0:
                self.target_xyz = obs[36:39]  # Goal position
                self.target_opening = 0.0  # Open the gripper

            hand_xyz = obs[0:3]
            hand_opening = obs[3]

            # Calculate the direction vector to the target
            direction = np.array(self.target_xyz) - np.array(hand_xyz)
            direction /= np.linalg.norm(direction)

            # Move towards the target position
            dx, dy, dz = direction * 0.1  # Move 1 cm towards the target

            # Open the gripper
            d_opening = 0.1

            action = np.array([dx, dy, dz, d_opening])
            self.step_count += 1

            return action

    return Controller()
