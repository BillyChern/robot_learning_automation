import numpy as np

class SweepController:
    def __init__(self):
        self.phase = 0
        self.opening = 1.0
        self.target_z = 0.05
        self.close_steps = 15
        self.close_count = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.opening = 1.0
        self.target_z = 0.05
        self.close_steps = 15
        self.close_count = 0
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        puck_x, puck_y, puck_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Open the gripper
            action = np.array([0.0, 0.0, 0.0, -1.0])
            if self.opening > 0.01:
                self.opening -= 0.01
                action[3] = self.opening
            else:
                self.phase = 1
        elif self.phase == 1:
            # Move hand to puck + 0.12 z
            dx = puck_x - hand_x
            dy = puck_y - hand_y
            dz = 0.12 - hand_z
            action = np.array([dx, dy, dz, 0.0])
        elif self.phase == 2:
            # Descend to target z
            dz = self.target_z - hand_z
            action = np.array([0.0, 0.0, dz, 0.0])
        elif self.phase == 3:
            # Close the gripper
            action = np.array([0.0, 0.0, 0.0, 1.0])
            if self.opening < 0.99:
                self.opening += 0.01
                action[3] = self.opening
            else:
                self.close_count += 1
                if self.close_count >= self.close_steps:
                    self.phase = 4
        elif self.phase == 4:
            # Keep hand z about 0.06
            dz = 0.06 - hand_z
            action = np.array([0.0, 0.0, dz, 0.0])
        elif self.phase == 5:
            # Move to goal xy
            dx = goal_x - hand_x
            dy = goal_y - hand_y
            dz = 0.06 - hand_z
            action = np.array([dx, dy, dz, 0.0])
        elif self.phase == 6:
            # Hand to goal + 0.02 z
            dx = goal_x - hand_x
            dy = goal_y - hand_y
            dz = 0.02 - hand_z
            action = np.array([dx, dy, dz, 0.0])
        elif self.phase == 7:
            # Stay closed
            action = np.array([0.0, 0.0, 0.0, 1.0])

        return action

def make(task):
    return SweepController()
