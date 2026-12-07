import numpy as np

class SawyerButtonPusher:
    def __init__(self):
        self.target_position = None
        self.target_tolerance = 0.01  # Tolerance for considering the button pushed
        self.push_distance = 0.02  # Distance to push the button
        self.push_direction = np.array([0, 0.05, 0])  # Direction to push the button (y-axis)
        self.gripper_opening = 1.0  # Initial gripper opening
        self.gripper_closing_speed = 0.1  # Speed to close the gripper
        self.gripper_opening_speed = 0.1  # Speed to open the gripper
        self.push_speed = 0.05  # Speed to push the button

    def reset(self):
        self.target_position = None
        self.gripper_opening = 1.0

    def act(self, obs):
        hand_position = obs[:3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        if self.target_position is None:
            # Set the target position to the goal position
            self.target_position = goal_position

        # Calculate the distance to the target
        distance_to_target = np.linalg.norm(hand_position - self.target_position)

        # If the hand is close to the target, start pushing the button
        if distance_to_target < self.target_tolerance:
            # Move the hand in the push direction
            action = np.clip(self.push_speed * self.push_direction, -1, 1)
            # Close the gripper
            self.gripper_opening = max(0, self.gripper_opening - self.gripper_closing_speed)
        else:
            # Move the hand towards the target
            action = np.clip(10.0 * (self.target_position - hand_position), -1, 1)
            # Keep the gripper open
            self.gripper_opening = min(1, self.gripper_opening + self.gripper_opening_speed)

        # Append the gripper action
        action = np.append(action, self.gripper_opening)

        return action

def make(task):
    return SawyerButtonPusher()
