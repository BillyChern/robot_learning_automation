import numpy as np

class SawyerController:
    def __init__(self):
        self.step = 0
        self.goal_reached = False

    def reset(self):
        self.step = 0
        self.goal_reached = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the object
        to_object = np.clip(10.0 * (object1_pos - hand_pos), -1, 1)

        # Calculate the direction to the goal
        to_goal = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)

        # If the hand is open and the object is close enough, close the hand
        if hand_opening > 0.5 and np.linalg.norm(hand_pos - object1_pos) < 0.05:
            finger_effort = 1.0
        else:
            finger_effort = 0.0

        # If the object is in the hand, move towards the goal
        if hand_opening < 0.5:
            action = to_goal
        else:
            action = to_object

        # Add a small random noise to the action for exploration
        action += np.random.normal(0, 0.1, 3)

        # Ensure the action is within bounds
        action = np.clip(action, -1, 1)

        # Append the finger effort
        action = np.append(action, finger_effort)

        self.step += 1

        return action

def make(task):
    return SawyerController()
