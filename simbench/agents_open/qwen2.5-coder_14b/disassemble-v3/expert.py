import numpy as np

class NutLifter:
    def __init__(self):
        self.step = 0

    def reset(self):
        self.step = 0

    def act(self, obs):
        hand_pos = obs[:3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the nut
        direction_to_nut = np.clip(10.0 * (object1_pos - hand_pos), -1, 1)

        # If the nut is close enough, start lifting
        if np.linalg.norm(hand_pos - object1_pos) < 0.05:
            # Move up slightly
            direction_to_nut[2] = 1.0
            # Close the gripper
            finger_effort = -1.0
        else:
            # Keep the gripper open
            finger_effort = 1.0

        # Limit the number of steps to avoid infinite loops
        if self.step > 400:
            direction_to_nut = np.zeros(3)
            finger_effort = 0.0

        self.step += 1
        return np.array([direction_to_nut[0], direction_to_nut[1], direction_to_nut[2], finger_effort])

def make(task):
    return NutLifter()
