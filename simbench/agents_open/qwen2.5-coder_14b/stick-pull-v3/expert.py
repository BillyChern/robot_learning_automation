import numpy as np

class SawyerController:
    def __init__(self):
        self.step = 0
        self.goal = None
        self.object1 = None
        self.object2 = None
        self.gripper_open = True
        self.stick_picked_up = False
        self.stick_in_hand = False
        self.thermos_pulled = False

    def reset(self):
        self.step = 0
        self.gripper_open = True
        self.stick_picked_up = False
        self.stick_in_hand = False
        self.thermos_pulled = False

    def act(self, obs):
        self.step += 1
        hand = obs[:3]
        gripper_opening = obs[3]
        object1 = obs[4:7]
        object2 = obs[11:14]
        goal = obs[36:39]

        if self.step == 1:
            self.goal = goal
            self.object1 = object1
            self.object2 = object2

        if self.gripper_open and not self.stick_picked_up:
            # Move to the stick and close the gripper
            action = np.clip(10.0 * (self.object1 - hand), -1, 1)
            if np.linalg.norm(self.object1 - hand) < 0.02:
                self.gripper_open = False
                self.stick_picked_up = True
            return np.append(action, -1.0)  # Close the gripper

        if self.stick_picked_up and not self.stick_in_hand:
            # Ensure the stick is in the gripper
            if gripper_opening < 0.5:
                self.stick_in_hand = True
            return np.array([0.0, 0.0, 0.0, 0.0])  # Hold the stick

        if self.stick_in_hand and not self.thermos_pulled:
            # Move to the thermos and pull it towards the goal
            action = np.clip(10.0 * (self.object2 - hand), -1, 1)
            if np.linalg.norm(self.object2 - hand) < 0.02:
                self.thermos_pulled = True
            return np.append(action, 0.0)  # Keep the gripper closed

        if self.thermos_pulled:
            # Move the thermos towards the goal
            action = np.clip(10.0 * (self.goal - hand), -1, 1)
            return np.append(action, 0.0)  # Keep the gripper closed

        return np.array([0.0, 0.0, 0.0, 0.0])  # Hold the position

def make(task):
    return SawyerController()
