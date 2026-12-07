import numpy as np

class SawyerController:
    def __init__(self):
        self.target_z = 0.195  # Target z position for the gripper
        self.target_opening = 0.0  # Target opening for the gripper
        self.grasp_distance = 0.05  # Distance to grasp the object
        self.goal_tolerance = 0.01  # Tolerance for reaching the goal

    def reset(self):
        pass

    def act(self, obs):
        hand = obs[:3]
        hand_opening = obs[3]
        object1 = obs[4:7]
        goal = obs[36:39]

        # Calculate the distance to the object
        distance_to_object = np.linalg.norm(hand - object1)

        # Move the gripper towards the object
        if distance_to_object > self.grasp_distance:
            action = np.clip(10.0 * (object1 - hand), -1, 1)
            action = np.append(action, np.clip(10.0 * (self.target_opening - hand_opening), -1, 1))
        else:
            # Once close to the object, open the gripper to grasp it
            action = np.array([0, 0, 0, -1])

        # Move the object to the goal position
        if hand_opening < 0.5:
            action = np.clip(10.0 * (goal - hand), -1, 1)
            action[2] = np.clip(10.0 * (self.target_z - hand[2]), -1, 1)
            action[3] = 0  # Keep the gripper closed

        return action

def make(task):
    return SawyerController()
