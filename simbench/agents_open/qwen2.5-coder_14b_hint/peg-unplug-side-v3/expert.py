import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 'open'
        self.close_steps = 0
        self.target_z = 0.10
        self.goal_reached = False

    def reset(self):
        self.phase = 'open'
        self.close_steps = 0
        self.goal_reached = False

    def act(self, obs):
        hand = obs[:3]
        opening = obs[3]
        peg = obs[4:7]
        goal = obs[36:39]

        if self.phase == 'open':
            if opening > 0.9:
                self.phase = 'move_to_peg'
            return np.array([0, 0, 0, -1])

        if self.phase == 'move_to_peg':
            target = peg + np.array([0, 0, self.target_z])
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.01:
                self.phase = 'descend'
            return action

        if self.phase == 'descend':
            target = peg
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.01:
                self.phase = 'close'
            return action

        if self.phase == 'close':
            self.close_steps += 1
            if self.close_steps >= 15:
                self.phase = 'pull_to_goal'
            return np.array([0, 0, 0, 1])

        if self.phase == 'pull_to_goal':
            target = goal
            action = np.clip(10.0 * (target - hand), -1, 1)
            if np.linalg.norm(target - hand) < 0.07:
                self.goal_reached = True
            return action

        return np.array([0, 0, 0, 0])

def make(task):
    return SawyerController()
