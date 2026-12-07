import numpy as np

class PlateSlider:
    def __init__(self):
        self.goal_reached = False
        self.step_count = 0

    def reset(self):
        self.goal_reached = False
        self.step_count = 0

    def act(self, obs):
        hand_pos = obs[:3]
        goal_pos = obs[36:39]
        object1_pos = obs[4:7]
        object1_quat = obs[7:11]
        object2_pos = obs[11:18]
        object2_quat = obs[18:22]

        # Check if object2 is being used (non-zero position)
        if np.any(object2_pos != 0):
            # If object2 is being used, ignore it and focus on object1
            object_pos = object1_pos
            object_quat = object1_quat
        else:
            object_pos = object2_pos
            object_quat = object2_quat

        # Calculate the direction vector from the hand to the object
        direction_to_object = object_pos - hand_pos

        # Calculate the direction vector from the hand to the goal
        direction_to_goal = goal_pos - hand_pos

        # Calculate the distance to the object
        distance_to_object = np.linalg.norm(direction_to_object)

        # Calculate the distance to the goal
        distance_to_goal = np.linalg.norm(direction_to_goal)

        # If the hand is close to the object, start moving towards the goal
        if distance_to_object < 0.05:
            # Move towards the goal
            action = np.clip(10.0 * direction_to_goal, -1, 1)
            # Close the gripper if it's not already closed
            if obs[3] > 0.5:
                action[3] = -1.0
        else:
            # Move towards the object
            action = np.clip(10.0 * direction_to_object, -1, 1)
            # Open the gripper if it's not already open
            if obs[3] < 0.5:
                action[3] = 1.0

        # Increment step count
        self.step_count += 1

        # Check if the goal is reached
        if distance_to_goal < 0.01 and self.step_count > 100:
            self.goal_reached = True

        return action

def make(task):
    return PlateSlider()
