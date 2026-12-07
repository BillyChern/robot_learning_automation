import numpy as np

class PushMugController:
    def __init__(self):
        self.target_position = None
        self.target_tolerance = 0.02  # 2 cm tolerance for goal position
        self.max_steps = 500
        self.current_step = 0

    def reset(self):
        self.current_step = 0
        self.target_position = None

    def act(self, obs):
        self.current_step += 1

        # Extract relevant information from the observation
        hand_position = obs[:3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        # If the target position is not set, set it to the goal position
        if self.target_position is None:
            self.target_position = goal_position

        # Calculate the direction vector to the target position
        direction_vector = self.target_position - hand_position

        # Calculate the distance to the target position
        distance_to_target = np.linalg.norm(direction_vector)

        # If the distance to the target is within the tolerance, open the gripper and move away
        if distance_to_target < self.target_tolerance:
            # Open the gripper
            finger_effort = -1.0
            # Move away from the target
            direction_vector = -direction_vector / np.linalg.norm(direction_vector)
            dx, dy, dz = direction_vector * 0.1  # Move 1 cm away
        else:
            # Move towards the target
            direction_vector = direction_vector / np.linalg.norm(direction_vector)
            dx, dy, dz = direction_vector * 0.1  # Move 1 cm towards the target
            # Close the gripper
            finger_effort = 1.0

        # Clip the actions to the range [-1, 1]
        action = np.clip(np.array([dx, dy, dz, finger_effort]), -1, 1)

        # If the maximum number of steps is reached, open the gripper and move away
        if self.current_step >= self.max_steps:
            finger_effort = -1.0
            direction_vector = -direction_vector / np.linalg.norm(direction_vector)
            dx, dy, dz = direction_vector * 0.1  # Move 1 cm away
            action = np.clip(np.array([dx, dy, dz, finger_effort]), -1, 1)

        return action

def make(task):
    return PushMugController()
