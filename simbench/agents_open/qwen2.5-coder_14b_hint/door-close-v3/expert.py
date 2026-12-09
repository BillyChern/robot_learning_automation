import numpy as np

class DoorCloser:
    def __init__(self):
        self.phase = 0
        self.target_position = None
        self.goal_position = None

    def reset(self):
        self.phase = 0
        self.target_position = None
        self.goal_position = None

    def act(self, obs):
        hand_position = obs[:3]
        hand_opening = obs[3]
        object1_position = obs[4:7]
        goal_position = obs[36:39]

        if self.phase == 0:
            # Move hand to position in front of the door
            self.target_position = np.array([goal_position[0] + 0.10, goal_position[1] - 0.15, goal_position[2]])
            self.phase = 1

        if self.phase == 1:
            # Swing the door open
            action = np.clip(10.0 * (self.target_position - hand_position), -1, 1)
            action = np.append(action, -1.0)  # Close the gripper
            if np.linalg.norm(hand_position - self.target_position) < 0.05:
                self.phase = 2

        if self.phase == 2:
            # Move hand to the goal position
            self.target_position = goal_position
            action = np.clip(10.0 * (self.target_position - hand_position), -1, 1)
            action = np.append(action, 1.0)  # Open the gripper
            if np.linalg.norm(object1_position - goal_position) < 0.08:
                self.phase = 3

        if self.phase == 3:
            # Hold the door closed
            action = np.zeros(4)
            action[3] = 1.0  # Keep the gripper open

        return action

def make(task):
    return DoorCloser()
