import numpy as np

class PullHandleUpController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.17
        self.close_threshold = 0.08
        self.lift_threshold = 0.25

    def reset(self):
        self.phase = 0

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        handle_x, handle_y, handle_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        if self.phase == 0:
            # Approach at handle height from the free side
            if hand_y < handle_y:
                dx = 0.01
            else:
                dx = -0.01
            dy = 0.0
            dz = 0.0
            effort = 0.0
        elif self.phase == 1:
            # Get the fingertips under the bar
            if hand_x < handle_x:
                dx = 0.01
            else:
                dx = -0.01
            dy = 0.0
            dz = 0.0
            effort = 1.0
        elif self.phase == 2:
            # Close the fingers
            dx = 0.0
            dy = 0.0
            dz = 0.0
            effort = 1.0
        elif self.phase == 3:
            # Lift slowly to z 0.25 keeping xy
            if hand_z < self.lift_threshold:
                dz = 0.01
            else:
                dz = 0.0
            dx = 0.0
            dy = 0.0
            effort = 0.0
        elif self.phase == 4:
            # Check if success
            if abs(handle_z - goal_z) < self.close_threshold:
                return np.array([0.0, 0.0, 0.0, 0.0])
            else:
                dz = 0.01
                dx = 0.0
                dy = 0.0
                effort = 0.0

        return np.array([dx, dy, dz, effort])

def make(task):
    return PullHandleUpController()
