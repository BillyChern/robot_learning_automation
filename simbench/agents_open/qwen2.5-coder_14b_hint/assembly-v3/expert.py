import numpy as np

class NutPegController:
    def __init__(self):
        self.phase = 0
        self.steps = 0
        self.goal = None
        self.handle_pos = None
        self.ring_pos = None

    def reset(self):
        self.phase = 0
        self.steps = 0
        self.goal = None
        self.handle_pos = None
        self.ring_pos = None

    def act(self, obs):
        if self.phase == 0:
            # Open the gripper
            action = np.array([0, 0, 0, -1])
            self.phase += 1
        elif self.phase == 1:
            # Move to the handle position + 0.12 in z
            self.handle_pos = obs[4:7]
            target_pos = self.handle_pos + np.array([0, 0, 0.12])
            action = np.clip(10.0 * (target_pos - obs[0:3]), -1, 1)
            if np.linalg.norm(obs[0:3] - target_pos) < 0.01:
                self.phase += 1
        elif self.phase == 2:
            # Descend to z = 0.05
            target_pos = np.array([obs[0], obs[1], 0.05])
            action = np.clip(10.0 * (target_pos - obs[0:3]), -1, 1)
            if np.linalg.norm(obs[0:3] - target_pos) < 0.01:
                self.phase += 1
        elif self.phase == 3:
            # Close the gripper for 15 steps
            action = np.array([0, 0, 0, 1])
            self.steps += 1
            if self.steps >= 15:
                self.phase += 1
        elif self.phase == 4:
            # Lift to z = 0.25
            target_pos = np.array([obs[0], obs[1], 0.25])
            action = np.clip(10.0 * (target_pos - obs[0:3]), -1, 1)
            if np.linalg.norm(obs[0:3] - target_pos) < 0.01:
                self.phase += 1
        elif self.phase == 5:
            # Move hand to (goal x + 0.13, goal y, 0.25)
            self.goal = obs[36:39]
            target_pos = np.array([self.goal[0] + 0.13, self.goal[1], 0.25])
            action = np.clip(10.0 * (target_pos - obs[0:3]), -1, 1)
            if np.linalg.norm(obs[0:3] - target_pos) < 0.01:
                self.phase += 1
        elif self.phase == 6:
            # Descend to goal z + 0.05 hand height
            target_pos = np.array([self.goal[0], self.goal[1], self.goal[2] + 0.05])
            action = np.clip(10.0 * (target_pos - obs[0:3]), -1, 1)
            if np.linalg.norm(obs[0:3] - target_pos) < 0.01:
                self.phase += 1
        elif self.phase == 7:
            # Open the gripper to drop the nut
            action = np.array([0, 0, 0, -1])
            self.phase += 1
        else:
            # Hold the position
            action = np.array([0, 0, 0, 0])

        return action

def make(task):
    return NutPegController()
