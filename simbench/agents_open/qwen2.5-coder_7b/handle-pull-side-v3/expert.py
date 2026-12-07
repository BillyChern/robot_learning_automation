import numpy as np

class PullHandleUpController:
    def __init__(self):
        self.target_height = 0.25
        self.close_threshold = 0.05
        self.open_threshold = 0.01
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def reset(self):
        self.target_height = 0.25
        self.close_threshold = 0.05
        self.open_threshold = 0.01
        self.close_effort = 0.5
        self.open_effort = -0.5
        self.move_speed = 0.1

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        object_x, object_y, object_z = obs[4], obs[5], obs[6]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]

        # Move towards the handle from the side
        if abs(hand_x - object_x) > abs(hand_y - object_y):
            if hand_x < object_x:
                dx = self.move_speed
            else:
                dx = -self.move_speed
            dy = 0
        else:
            if hand_y < object_y:
                dy = self.move_speed
            else:
                dy = -self.move_speed
            dx = 0

        # Adjust height towards the target
        if hand_z < self.target_height:
            dz = self.move_speed
        else:
            dz = -self.move_speed

        # Open or close the gripper
        if hand_z < object_z - self.close_threshold:
            effort = self.close_effort
        elif hand_z > object_z + self.open_threshold:
            effort = self.open_effort
        else:
            effort = 0

        return np.array([dx, dy, dz, effort])

def make(task):
    return PullHandleUpController()
