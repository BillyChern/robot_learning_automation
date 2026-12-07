import numpy as np

class PushPuckController:
    def __init__(self):
        self.goal = None
        self.grabbed = False
        self.grabbed_pos = None
        self.grabbed_quat = None
        self.grabbed_time = None
        self.grabbed_dist = None

    def reset(self, obs):
        self.goal = obs[36:39]
        self.grabbed = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_pos = obs[:3]
        object1_pos = obs[4:7]
        object1_quat = obs[7:11]
        goal = self.goal

        if not self.grabbed:
            # Try to grab the puck
            dist_to_puck = np.linalg.norm(hand_pos - object1_pos)
            if dist_to_puck < 0.05:
                self.grabbed = True
                self.grabbed_pos = object1_pos
                self.grabbed_quat = object1_quat
                self.grabbed_time = 0
                self.grabbed_dist = dist_to_puck

        if self.grabbed:
            # Move the puck towards the goal
            action = np.clip(10.0 * (goal - self.grabbed_pos), -1, 1)
            action[3] = -1.0  # Close the gripper
            self.grabbed_time += 1
            if self.grabbed_time > 50:
                self.grabbed = False
            return action

        # Move the hand towards the puck
        action = np.clip(10.0 * (object1_pos - hand_pos), -1, 1)
        action[3] = 0.0  # Open the gripper
        return action

def make(task):
    return PushPuckController()
