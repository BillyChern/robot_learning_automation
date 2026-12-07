import numpy as np

class SawyerController:
    def __init__(self):
        self.goal = np.array([0.0, 0.84, 0.02])
        self.target_height = 0.05
        self.grasp_distance = 0.03
        self.release_distance = 0.01
        self.state = 'approach'
        self.step_count = 0

    def reset(self):
        self.state = 'approach'
        self.step_count = 0

    def act(self, obs):
        hand = obs[:3]
        object1 = obs[4:7]
        object2 = obs[11:14]
        object1_distance = np.linalg.norm(hand - object1)
        goal_distance = np.linalg.norm(hand - self.goal)

        if self.state == 'approach':
            if object1_distance > self.grasp_distance:
                action = np.clip(10.0 * (object1 - hand), -1, 1)
                action[2] = np.clip(10.0 * (self.target_height - hand[2]), -1, 1)
                if action[2] > 0:
                    action[2] = 1.0
            else:
                self.state = 'grasp'
                action = np.array([0, 0, 0, -1.0])
        elif self.state == 'grasp':
            if obs[3] < 0.9:
                self.state = 'lift'
                action = np.array([0, 0, 0.5, 0.0])
            else:
                action = np.array([0, 0, 0, -1.0])
        elif self.state == 'lift':
            if hand[2] > self.target_height + 0.1:
                self.state = 'move_to_goal'
                action = np.clip(10.0 * (self.goal[:2] - hand[:2]), -1, 1)
                action[2] = 0.0
            else:
                action = np.array([0, 0, 0.5, 0.0])
        elif self.state == 'move_to_goal':
            if goal_distance > self.release_distance:
                action = np.clip(10.0 * (self.goal - hand), -1, 1)
                action[2] = 0.0
            else:
                self.state = 'release'
                action = np.array([0, 0, 0, 1.0])
        elif self.state == 'release':
            action = np.array([0, 0, 0, 1.0])
            if obs[3] > 0.9:
                self.state = 'done'
        else:
            action = np.array([0, 0, 0, 0])

        self.step_count += 1
        if self.step_count > 500:
            self.state = 'done'

        return action

def make(task):
    return SawyerController()
