import numpy as np

class SawyerController:
    def __init__(self):
        self.step_count = 0
        self.target_height = 0.215  # Height of the button
        self.target_tolerance = 0.01  # Tolerance for pressing the button
        self.approach_distance = 0.1  # Distance to approach the button before pressing

    def reset(self):
        self.step_count = 0

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = goal_pos - hand_pos

        # Calculate the distance to the goal
        distance_to_goal = np.linalg.norm(direction_to_goal)

        # Calculate the desired position above the button
        desired_pos_above_button = np.array([goal_pos[0], goal_pos[1], self.target_height])

        # Calculate the direction to the desired position above the button
        direction_to_button = desired_pos_above_button - hand_pos

        # Calculate the distance to the desired position above the button
        distance_to_button = np.linalg.norm(direction_to_button)

        # If the hand is above the button and close enough, start pressing
        if distance_to_button < self.approach_distance:
            # Calculate the direction to press the button
            direction_to_press = np.array([0, 0, -1])

            # Calculate the desired position to press the button
            desired_pos_pressing = desired_pos_above_button + direction_to_press * self.target_tolerance

            # Calculate the direction to the desired position to press the button
            direction_to_pressing = desired_pos_pressing - hand_pos

            # Calculate the distance to the desired position to press the button
            distance_to_pressing = np.linalg.norm(direction_to_pressing)

            # If the hand is close enough to the desired position to press the button, start pressing
            if distance_to_pressing < self.target_tolerance:
                # Close the gripper
                finger_effort = -1.0
            else:
                # Move the hand towards the desired position to press the button
                action = np.clip(10.0 * direction_to_pressing, -1, 1)
                action = np.append(action, 0.0)  # No finger effort yet
                return action
        else:
            # Move the hand towards the desired position above the button
            action = np.clip(10.0 * direction_to_button, -1, 1)
            action = np.append(action, 0.0)  # No finger effort yet
            return action

        # If the hand is pressing the button, keep pressing
        if finger_effort == -1.0:
            # Keep pressing the button
            action = np.array([0, 0, 0, finger_effort])
            return action

        # If the hand is not pressing the button, move the hand towards the desired position above the button
        action = np.clip(10.0 * direction_to_button, -1, 1)
        action = np.append(action, 0.0)  # No finger effort yet
        return action

def make(task):
    return SawyerController()
