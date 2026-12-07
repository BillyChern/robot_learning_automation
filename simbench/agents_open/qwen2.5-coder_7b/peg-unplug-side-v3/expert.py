import numpy as np

class PegUnplugController:
    def __init__(self):
        self.goal = None
        self.grasp_offset = np.array([0.0, 0.0, 0.0])
        self.grasp_width = 0.02
        self.grasp_effort = 0.5
        self.pull_speed = 0.1
        self.pull_distance = 0.05
        self.pull_threshold = 0.01
        self.pull_direction = np.array([1.0, 0.0, 0.0])
        self.pull_steps = 0
        self.pull_max_steps = 50

    def reset(self, obs):
        self.goal = np.array(obs[36:39])
        self.grasp_offset = np.array(obs[4:7]) - np.array(obs[0:3])
        self.pull_steps = 0
        return np.array([0.0, 0.0, 0.0, self.grasp_effort])

    def act(self, obs):
        hand = np.array(obs[0:3])
        object1 = np.array(obs[4:7])
        object1_quat = np.array(obs[7:11])
        goal = self.goal

        # Calculate the direction to pull the peg
        pull_direction = goal - object1
        pull_direction /= np.linalg.norm(pull_direction)

        # Calculate the distance to the goal
        pull_distance = np.linalg.norm(pull_direction)

        # If the peg is close enough to the goal, stop pulling
        if pull_distance < self.pull_threshold:
            return np.array([0.0, 0.0, 0.0, 0.0])

        # If the pull steps exceed the maximum, stop pulling
        if self.pull_steps >= self.pull_max_steps:
            return np.array([0.0, 0.0, 0.0, 0.0])

        # Calculate the pull action
        pull_action = self.pull_speed * pull_direction * self.pull_distance
        pull_action[2] = 0.0  # No vertical movement

        # Update the pull steps
        self.pull_steps += 1

        return np.array([pull_action[0], pull_action[1], pull_action[2], self.grasp_effort])

def make(task):
    return PegUnplugController()
