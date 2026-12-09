import numpy as np

class SawyerPushController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.goal = None
        self.ball = None
        self.hand = None
        self.open = True

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.open = True

    def act(self, obs):
        self.hand = obs[:3]
        self.ball = obs[4:7]
        self.goal = obs[36:39]

        if self.phase == 0:  # Open the gripper
            if self.open:
                action = np.array([0, 0, 0, -1])
                self.open = False
            else:
                self.phase = 1
                action = np.array([0, 0, 0, 0])
        elif self.phase == 1:  # Move hand to ball + 0.12 z
            target = np.array([self.ball[0], self.ball[1], self.ball[2] + 0.12])
            action = np.clip(10.0 * (target - self.hand), -1, 1)
            if np.linalg.norm(target - self.hand) < 0.01:
                self.phase = 2
        elif self.phase == 2:  # Descend (hand stops near 0.05)
            target = np.array([self.ball[0], self.ball[1], 0.05])
            action = np.clip(10.0 * (target - self.hand), -1, 1)
            if np.linalg.norm(target - self.hand) < 0.01:
                self.phase = 3
                self.steps = 0
        elif self.phase == 3:  # Close the gripper
            action = np.array([0, 0, 0, 1])
            self.steps += 1
            if self.steps >= 15:
                self.phase = 4
        elif self.phase == 4:  # Keep hand z about 0.06
            target = np.array([self.hand[0], self.hand[1], 0.06])
            action = np.clip(10.0 * (target - self.hand), -1, 1)
            if np.linalg.norm(target - self.hand) < 0.01:
                self.phase = 5
        elif self.phase == 5:  # Move xy to goal
            target = np.array([self.goal[0], self.goal[1], self.hand[2]])
            action = np.clip(10.0 * (target - self.hand), -1, 1)
            if np.linalg.norm(target[:2] - self.hand[:2]) < 0.01:
                self.phase = 6
        elif self.phase == 6:  # Go to goal + 0.03 z
            target = np.array([self.goal[0], self.goal[1], self.goal[2] + 0.03])
            action = np.clip(10.0 * (target - self.hand), -1, 1)
            if np.linalg.norm(target - self.hand) < 0.01:
                self.phase = 7
        elif self.phase == 7:  # Stay closed
            action = np.array([0, 0, 0, 1])

        # Ensure the action is of size 4
        if action.size != 4:
            action = np.pad(action, (0, 4 - action.size), 'constant')

        return action

def make(task):
    return SawyerPushController()
