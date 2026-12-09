import numpy as np

class SlidePlateController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.05
        self.drag_start = None
        self.drag_threshold = 0.07

    def reset(self):
        self.phase = 0
        self.target_z = 0.05
        self.drag_start = None
        return np.array([0.0, 0.0, 0.10, 0.0])  # Move gripper up by 10mm

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        plate_x, plate_y, plate_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Move hand to plate + (0, 0, 0.10)
            action = np.array([0.0, 0.0, 0.10, 0.0])
            if hand_z >= plate_z + 0.10:
                self.phase = 1
        elif self.phase == 1:
            # Descend onto the plate (target plate z, hand stops at 0.05)
            action = np.array([0.0, 0.0, -0.05, 0.0])
            if hand_z <= self.target_z:
                self.phase = 2
        elif self.phase == 2:
            # Drive the hand to goal + (0, 0, 0.01) for about 100 steps
            action = np.array([goal_x - hand_x, goal_y - hand_y, 0.01, 0.0])
            if np.linalg.norm([goal_x - hand_x, goal_y - hand_y]) < 0.01:
                self.phase = 3
        elif self.phase == 3:
            # Check if plate is within 0.07 of goal
            if np.linalg.norm([plate_x - goal_x, plate_y - goal_y]) < self.drag_threshold:
                return np.array([0.0, 0.0, 0.0, 0.0])  # Stop
            else:
                # Drive the hand to goal + (0, 0, 0.01) for about 100 steps
                action = np.array([goal_x - hand_x, goal_y - hand_y, 0.01, 0.0])
        else:
            return np.array([0.0, 0.0, 0.0, 0.0])  # Stop

        return action

def make(task):
    return SlidePlateController()
