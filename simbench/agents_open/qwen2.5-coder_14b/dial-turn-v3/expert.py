import numpy as np

class DialRotator:
    def __init__(self):
        self.target_height = 0.03
        self.target_distance = 0.15
        self.approach_distance = 0.05
        self.gripper_open = 1.0
        self.gripper_close = 0.0
        self.step = 0

    def reset(self):
        self.step = 0
        return np.array([0.0, 0.0, 0.0, self.gripper_open])

    def act(self, obs):
        hand_pos = obs[:3]
        object_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate direction to the goal
        direction = goal_pos - hand_pos
        direction /= np.linalg.norm(direction)

        # Move towards the goal
        if self.step < 100:
            target_pos = hand_pos + direction * self.approach_distance
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, self.gripper_open)
        else:
            # Once close, start rotating the dial
            if np.linalg.norm(hand_pos - object_pos) < 0.05:
                # Rotate the dial by moving in a circular path around the object
                radius = 0.02
                angle = self.step * 0.05
                target_pos = object_pos + np.array([radius * np.cos(angle), radius * np.sin(angle), self.target_height])
                action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
                action = np.append(action, self.gripper_close)
            else:
                # Move to the object
                target_pos = object_pos + np.array([0, 0, self.target_height])
                action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
                action = np.append(action, self.gripper_open)

        self.step += 1
        return action

def make(task):
    return DialRotator()
