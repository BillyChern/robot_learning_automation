import numpy as np

class MugPullController:
    def __init__(self):
        self.phase = 0
        self.open_steps = 0
        self.close_steps = 0
        self.target_z = 0.05
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.open_steps = 0
        self.close_steps = 0
        self.target_z = 0.05
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        mug_x, mug_y, mug_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if not self.goal_reached:
            if self.phase == 0:
                # Move to mug + 0.12 z
                dx = np.clip(10.0 * (mug_x - hand_x), -1, 1)
                dy = np.clip(10.0 * (mug_y - hand_y), -1, 1)
                dz = np.clip(10.0 * (mug_z + 0.12 - hand_z), -1, 1)
                action = np.array([dx, dy, dz, 0.0])
                if abs(mug_x - hand_x) < 0.01 and abs(mug_y - hand_y) < 0.01 and abs(mug_z + 0.12 - hand_z) < 0.01:
                    self.phase = 1
                    self.target_z = mug_z + 0.03
            elif self.phase == 1:
                # Descend to mug z + 0.03
                dz = np.clip(10.0 * (self.target_z - hand_z), -1, 1)
                action = np.array([0.0, 0.0, dz, 0.0])
                if abs(self.target_z - hand_z) < 0.01:
                    self.phase = 2
                    self.open_steps = 0
            elif self.phase == 2:
                # Close gripper
                if self.open_steps < 15:
                    action = np.array([0.0, 0.0, 0.0, -1.0])
                    self.open_steps += 1
                else:
                    self.phase = 3
                    self.target_z = 0.05
            elif self.phase == 3:
                # Raise hand to z 0.05-0.08
                dz = np.clip(10.0 * (self.target_z - hand_z), -1, 1)
                action = np.array([0.0, 0.0, dz, 0.0])
                if abs(self.target_z - hand_z) < 0.01:
                    self.phase = 4
                    self.target_z = goal_z + 0.03
            elif self.phase == 4:
                # Move to goal xy with hand z goal + 0.03
                dx = np.clip(10.0 * (goal_x - hand_x), -1, 1)
                dy = np.clip(10.0 * (goal_y - hand_y), -1, 1)
                dz = np.clip(10.0 * (self.target_z - hand_z), -1, 1)
                action = np.array([dx, dy, dz, 0.0])
                if abs(goal_x - hand_x) < 0.01 and abs(goal_y - hand_y) < 0.01 and abs(self.target_z - hand_z) < 0.01:
                    self.goal_reached = True
                    action = np.array([0.0, 0.0, 0.0, 0.0])
        else:
            action = np.array([0.0, 0.0, 0.0, 0.0])

        return action

def make(task):
    return MugPullController()
