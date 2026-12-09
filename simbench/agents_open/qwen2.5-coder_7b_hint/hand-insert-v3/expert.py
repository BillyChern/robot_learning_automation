import numpy as np

class PushBlockIntoHole:
    def __init__(self):
        self.phase = 0
        self.open_steps = 0
        self.close_steps = 0
        self.lift_steps = 0
        self.move_xy_steps = 0
        self.descend_steps = 0

    def reset(self):
        self.phase = 0
        self.open_steps = 0
        self.close_steps = 0
        self.lift_steps = 0
        self.move_xy_steps = 0
        self.descend_steps = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        block_x, block_y, block_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:  # Open
            action = np.array([0.0, 0.0, 0.0, -1.0])
            self.open_steps += 1
            if self.open_steps >= 15:
                self.phase = 1
                self.open_steps = 0
        elif self.phase == 1:  # Hand to block + 0.12 z
            action = np.array([block_x - hand_x, block_y - hand_y, 0.12 - (hand_z - block_z), 0.0])
            if np.linalg.norm([block_x - hand_x, block_y - hand_y, 0.12 - (hand_z - block_z)]) < 0.01:
                self.phase = 2
                self.close_steps = 0
        elif self.phase == 2:  # Descend
            action = np.array([0.0, 0.0, -0.05, 0.0])
            if hand_z - block_z < 0.05:
                self.phase = 3
                self.lift_steps = 0
        elif self.phase == 3:  # Close
            action = np.array([0.0, 0.0, 0.0, -1.0])
            self.close_steps += 1
            if self.close_steps >= 15:
                self.phase = 4
                self.close_steps = 0
        elif self.phase == 4:  # Lift to z 0.10
            action = np.array([0.0, 0.0, 0.10 - hand_z, 0.0])
            if hand_z >= 0.10:
                self.phase = 5
                self.move_xy_steps = 0
        elif self.phase == 5:  # Move xy to the goal
            action = np.array([goal_x - hand_x, goal_y - hand_y, 0.0, 0.0])
            if np.linalg.norm([goal_x - hand_x, goal_y - hand_y]) < 0.01:
                self.phase = 6
                self.descend_steps = 0
        elif self.phase == 6:  # Descend toward the goal and stay closed
            action = np.array([0.0, 0.0, -0.05, 0.0])
            if hand_z - goal_z < 0.01:
                self.phase = 7

        return action

def make(task):
    return PushBlockIntoHole()
