import numpy as np

class DrawerCloser:
    def __init__(self):
        self.target_z = 0.14  # Target height for the drawer handle
        self.target_x = 0.0   # Target x position for the drawer handle
        self.target_y = 0.74  # Target y position for the drawer handle
        self.gripper_open = 1.0  # Initial gripper open state
        self.gripper_close = 0.0  # Gripper closed state
        self.gripper_threshold = 0.05  # Threshold to consider the gripper closed
        self.step_counter = 0  # Step counter to track the number of steps

    def reset(self):
        self.step_counter = 0
        return np.array([0.0, 0.0, 0.0, 1.0])  # Initial action: move to target position and open gripper

    def act(self, obs):
        self.step_counter += 1

        # Extract relevant observations
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = goal_xyz - hand_xyz

        # Calculate the distance to the goal
        distance_to_goal = np.linalg.norm(direction_to_goal)

        # Calculate the action to move towards the goal
        action_xyz = np.clip(10.0 * direction_to_goal, -1, 1)

        # Check if the gripper is close enough to the target position
        if distance_to_goal < 0.02:
            # If the gripper is open, close it
            if hand_opening > self.gripper_threshold:
                action_xyz = np.array([0.0, 0.0, 0.0, -1.0])
            else:
                # If the gripper is closed, move it towards the target position
                action_xyz = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)
        else:
            # If the gripper is not close enough to the target position, move it towards the target position
            action_xyz = np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)

        # Ensure the action has 4 elements
        if len(action_xyz) == 3:
            action_xyz = np.append(action_xyz, 0.0)

        return action_xyz

def make(task):
    return DrawerCloser()
