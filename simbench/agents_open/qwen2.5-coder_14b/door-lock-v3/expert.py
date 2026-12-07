import numpy as np

class DoorLockController:
    def __init__(self):
        self.target_position = np.array([0.0, 0.663, 0.111])
        self.target_tolerance = 0.05
        self.grasp_distance = 0.05
        self.gripper_closed = False
        self.steps_since_grasp = 0
        self.grasped = False

    def reset(self):
        self.gripper_closed = False
        self.steps_since_grasp = 0
        self.grasped = False

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        # Calculate distance to the goal
        distance_to_goal = np.linalg.norm(hand_position - goal_position)

        # Calculate distance to the object
        distance_to_object = np.linalg.norm(hand_position - object1_position)

        # Check if the hand is close enough to the goal
        if distance_to_goal < self.target_tolerance:
            # If the hand is close to the goal, try to grasp the object
            if not self.gripper_closed:
                # Move the hand towards the object
                direction_to_object = object1_position - hand_position
                action = np.clip(10.0 * direction_to_object, -1, 1)
                # Close the gripper
                action = np.append(action, -1.0)
                self.gripper_closed = True
                self.steps_since_grasp = 0
                self.grasped = False
            else:
                # If the gripper is closed, move the hand along the y-axis to rotate the lock
                if distance_to_object < self.grasp_distance:
                    self.grasped = True
                if self.grasped:
                    action = np.array([0.0, 0.1, 0.0, 0.0])
                    self.steps_since_grasp += 1
                    # Open the gripper after a few steps to release the lock
                    if self.steps_since_grasp > 50:
                        action[3] = 1.0
                        self.gripper_closed = False
                        self.grasped = False
                else:
                    # Move the hand towards the object to ensure a good grasp
                    direction_to_object = object1_position - hand_position
                    action = np.clip(10.0 * direction_to_object, -1, 1)
                    action = np.append(action, 0.0)
        else:
            # Move the hand towards the goal
            direction_to_goal = goal_position - hand_position
            action = np.clip(10.0 * direction_to_goal, -1, 1)
            # Keep the gripper open
            action = np.append(action, 1.0)

        return action

def make(task):
    return DoorLockController()
