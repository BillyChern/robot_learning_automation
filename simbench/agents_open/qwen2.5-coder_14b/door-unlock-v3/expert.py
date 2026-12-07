import numpy as np

class UnlockDoorController:
    def __init__(self):
        self.step = 0
        self.target_position = np.array([0.109, 0.663, 0.211])
        self.target_orientation = np.array([0, 0, 0, 1])  # Assuming the door is initially aligned with the table
        self.gripper_open = True
        self.approach_distance = 0.05  # Distance to approach the lock before attempting to rotate it
        self.rotation_speed = 0.1  # Speed of rotation

    def reset(self):
        self.step = 0
        self.gripper_open = True

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        object1_quaternion = obs[7:11]

        if self.gripper_open:
            # Move the gripper towards the lock
            direction = self.target_position - hand_position
            distance = np.linalg.norm(direction)
            if distance > self.approach_distance:
                action = np.clip(10.0 * direction / distance, -1, 1)
                action = np.append(action, 0)  # No change in finger effort
            else:
                # Close the gripper
                action = np.array([0, 0, 0, -1])
                self.gripper_open = False
        else:
            # Rotate the lock
            # Assuming the lock can be rotated by moving the gripper in the y-axis
            # This is a simplification and may need to be adjusted based on the actual lock mechanism
            if self.step < 100:
                action = np.array([0, self.rotation_speed, 0, 0])
            else:
                # Open the gripper and end the episode
                action = np.array([0, 0, 0, 1])
                self.gripper_open = True
                self.step = 0

        self.step += 1
        return action

def make(task):
    return UnlockDoorController()
