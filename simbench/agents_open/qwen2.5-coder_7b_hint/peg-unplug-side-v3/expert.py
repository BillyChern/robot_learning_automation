import numpy as np

class PegUnplugController:
    def __init__(self):
        self.phase = 0
        self.close_steps = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.close_steps = 0
        self.goal_reached = False
        return np.zeros(4)

    def act(self, obs):
        hand_x, hand_y, hand_z = obs[0], obs[1], obs[2]
        goal_x, goal_y, goal_z = obs[36], obs[37], obs[38]
        peg_x, peg_y, peg_z = obs[4], obs[5], obs[6]

        if self.phase == 0:
            # Move to peg + 0.10 z
            target_x = peg_x
            target_y = peg_y
            target_z = peg_z + 0.10
            action = np.clip(10.0 * (np.array([target_x, target_y, target_z]) - np.array([hand_x, hand_y, hand_z])), -1, 1)
            if np.linalg.norm(np.array([target_x, target_y, target_z]) - np.array([hand_x, hand_y, hand_z])) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Descend to the peg
            target_x = peg_x
            target_y = peg_y
            target_z = peg_z
            action = np.clip(10.0 * (np.array([target_x, target_y, target_z]) - np.array([hand_x, hand_y, hand_z])), -1, 1)
            if np.linalg.norm(np.array([target_x, target_y, target_z]) - np.array([hand_x, hand_y, hand_z])) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            # Close the gripper
            if self.close_steps < 15:
                action = np.array([0, 0, 0, 1])
                self.close_steps += 1
            else:
                self.phase = 3
        elif self.phase == 3:
            # Drive the hand to the goal
            target_x = goal_x
            target_y = goal_y
            target_z = goal_z
            action = np.clip(10.0 * (np.array([target_x, target_y, target_z]) - np.array([hand_x, hand_y, hand_z])), -1, 1)
            if np.linalg.norm(np.array([target_x, target_y, target_z]) - np.array([hand_x, hand_y, hand_z])) < 0.07:
                self.goal_reached = True
        else:
            action = np.zeros(4)

        if self.goal_reached:
            action = np.zeros(4)

        return action

def make(task):
    return PegUnplugController()
