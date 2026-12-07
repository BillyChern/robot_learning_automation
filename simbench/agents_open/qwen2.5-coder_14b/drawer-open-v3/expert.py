import numpy as np

class DrawerController:
    def __init__(self):
        self.target_distance = 0.15  # Distance to move the drawer handle
        self.target_height = 0.09    # Height of the drawer handle
        self.target_x = 0.0          # Target x position for the drawer handle
        self.gripper_closed = False  # Flag to check if the gripper is closed

    def reset(self):
        self.gripper_closed = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        object1_quat = obs[7:11]
        object2_pos = obs[11:15]
        object2_quat = obs[15:19]
        goal_pos = obs[36:39]

        # Calculate the direction vector from the hand to the object
        direction = object1_pos - hand_pos

        # Calculate the distance to the object
        distance = np.linalg.norm(direction)

        # Calculate the desired action
        action = np.zeros(4)

        if distance > 0.05:
            # Move towards the object
            action[:3] = np.clip(10.0 * direction / distance, -1, 1)
        else:
            # Close the gripper
            if hand_opening > 0.5:
                action[3] = 1.0
                self.gripper_closed = True
            else:
                # Move the drawer handle
                if self.gripper_closed:
                    target_pos = np.array([self.target_x, goal_pos[1], self.target_height])
                    direction_to_target = target_pos - hand_pos
                    distance_to_target = np.linalg.norm(direction_to_target)
                    if distance_to_target > 0.01:
                        action[:3] = np.clip(10.0 * direction_to_target / distance_to_target, -1, 1)
                    else:
                        # Stop moving
                        action[:3] = np.zeros(3)

        return action

def make(task):
    return DrawerController()
