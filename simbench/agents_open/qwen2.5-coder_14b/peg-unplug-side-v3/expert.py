import numpy as np

class SawyerUnplugController:
    def __init__(self):
        self.step_count = 0
        self.target_position = None
        self.target_orientation = None
        self.grasp_distance = 0.02
        self.release_distance = 0.05
        self.max_steps = 500

    def reset(self):
        self.step_count = 0
        self.target_position = None
        self.target_orientation = None

    def act(self, obs):
        self.step_count += 1

        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        object1_quaternion = obs[7:11]
        goal_position = obs[36:39]

        if self.target_position is None:
            # Initial target position is the object's position
            self.target_position = object1_position
            self.target_orientation = object1_quaternion

        # Calculate the direction vector from the hand to the target
        direction_vector = self.target_position - hand_position

        # Calculate the distance to the target
        distance_to_target = np.linalg.norm(direction_vector)

        # Calculate the action
        if distance_to_target > self.grasp_distance:
            # Move towards the target
            action = np.clip(10.0 * direction_vector, -1, 1)
            action = np.append(action, 0)  # No change in finger effort
        else:
            # Grasp the object
            if hand_opening > 0.5:
                action = np.array([0, 0, 0, 1])  # Close the gripper
            else:
                # Move the object to the goal position
                direction_to_goal = goal_position - hand_position
                distance_to_goal = np.linalg.norm(direction_to_goal)

                if distance_to_goal > self.release_distance:
                    action = np.clip(10.0 * direction_to_goal, -1, 1)
                    action = np.append(action, 0)  # No change in finger effort
                else:
                    # Release the object
                    action = np.array([0, 0, 0, -1])  # Open the gripper

        return action

def make(task):
    return SawyerUnplugController()
