import numpy as np

class SawyerController:
    def __init__(self):
        self.goal_reached = False
        self.step_count = 0
        self.object_picked_up = False

    def reset(self):
        self.goal_reached = False
        self.step_count = 0
        self.object_picked_up = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        object1_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the object
        object_dir = object1_pos - hand_pos

        # Calculate the direction to the goal
        goal_dir = goal_pos - hand_pos

        # Move towards the object if not picked up yet
        if not self.object_picked_up:
            action = np.clip(10.0 * object_dir, -1, 1)
            # If the hand is close to the object, close the gripper
            if np.linalg.norm(hand_pos - object1_pos) < 0.05 and hand_opening > 0.5:
                action = np.append(action, -1.0)  # Close the gripper
                self.object_picked_up = True
            else:
                action = np.append(action, 0.0)  # Keep the gripper open
        else:
            # Move towards the goal if the object is picked up
            action = np.clip(10.0 * goal_dir, -1, 1)
            # Keep the gripper closed
            action = np.append(action, -1.0)

        # If the object is in the gripper and close to the goal, stop moving
        if hand_opening < 0.5 and np.linalg.norm(hand_pos - goal_pos) < 0.05:
            action = np.zeros(4)  # Stop moving

        self.step_count += 1
        if self.step_count >= 500:
            self.goal_reached = True

        return action

def make(task):
    return SawyerController()
