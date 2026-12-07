import numpy as np

class PuckPushController:
    def __init__(self):
        self.goal = None
        self.object1 = None
        self.hand = None
        self.hand_opening = None

    def reset(self):
        self.goal = None
        self.object1 = None
        self.hand = None
        self.hand_opening = None

    def act(self, obs):
        if self.goal is None:
            self.goal = obs[36:39]
            self.object1 = obs[4:7]
            self.hand = obs[0:3]
            self.hand_opening = obs[3]

        # Calculate the direction to the goal
        direction_to_goal = self.goal - self.object1

        # Calculate the action to move the hand towards the goal
        action = np.clip(10.0 * direction_to_goal, -1, 1)

        # If the hand is not open, open it
        if self.hand_opening < 0.99:
            action[3] = 1.0
        else:
            action[3] = 0.0

        return action

def make(task):
    return PuckPushController()
