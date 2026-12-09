import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0  # 0: move to handle, 1: press down
        self.target_z = 0.17  # height of the handle
        self.goal_z = 0.075  # height of the pressed handle
        self.handle_reached = False

    def reset(self):
        self.phase = 0
        self.handle_reached = False

    def act(self, obs):
        hand_pos = obs[:3]
        handle_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the handle
        handle_dir = handle_pos - hand_pos
        handle_dist = np.linalg.norm(handle_dir)

        # Calculate the direction to the goal
        goal_dir = goal_pos - hand_pos
        goal_dist = np.linalg.norm(goal_dir)

        if self.phase == 0:
            # Move to the handle height from the side
            if handle_dist > 0.1:
                action = np.clip(10.0 * handle_dir, -1, 1)
                action[2] = 0.05  # Move up to handle height
            else:
                self.phase = 1
                self.handle_reached = True
                action = np.zeros(4)  # Stop moving

        elif self.phase == 1:
            # Press down the handle
            if not self.handle_reached:
                action = np.clip(10.0 * handle_dir, -1, 1)
                action[2] = 0.05  # Move up to handle height
            else:
                if hand_pos[2] > self.goal_z + 0.02:
                    action = np.zeros(4)  # Stop moving
                else:
                    action = np.zeros(4)
                    action[2] = -1.0  # Press down

        return action

def make(task):
    return SawyerController()
