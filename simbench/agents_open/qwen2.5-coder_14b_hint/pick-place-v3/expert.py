import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.close_steps = 0
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.close_steps = 0
        self.goal_reached = False

    def act(self, obs):
        hand_pos = obs[:3]
        puck_pos = obs[4:7]
        goal_pos = obs[36:39]

        if self.phase == 0:
            # Move hand above the puck
            target_pos = np.array([puck_pos[0], puck_pos[1], puck_pos[2] + 0.12])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, -1)  # Open gripper
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Descend onto the puck
            target_pos = np.array([puck_pos[0], puck_pos[1], 0.05])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, -1)  # Open gripper
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 2
        elif self.phase == 2:
            # Close the gripper
            action = np.array([0, 0, 0, 1])  # Close gripper
            self.close_steps += 1
            if self.close_steps >= 15:
                self.phase = 3
        elif self.phase == 3:
            # Lift the puck
            target_pos = np.array([puck_pos[0], puck_pos[1], 0.2])
            action = np.clip(10.0 * (target_pos - hand_pos), -1, 1)
            action = np.append(action, 1)  # Keep closing gripper
            if np.linalg.norm(hand_pos - target_pos) < 0.01:
                self.phase = 4
        elif self.phase == 4:
            # Move to the goal
            action = np.clip(10.0 * (goal_pos - hand_pos), -1, 1)
            action = np.append(action, 1)  # Keep closing gripper
            if np.linalg.norm(hand_pos - goal_pos) < 0.07:
                self.goal_reached = True

        return action

def make(task):
    return SawyerController()
