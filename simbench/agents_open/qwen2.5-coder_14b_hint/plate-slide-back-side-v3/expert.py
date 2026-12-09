import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.10
        self.lifted = False

    def reset(self):
        self.phase = 0
        self.target_z = 0.10
        self.lifted = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        plate_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:
            # Move hand to plate height
            target_hand_xyz = np.array([plate_xyz[0], plate_xyz[1], self.target_z])
            action = np.clip(10.0 * (target_hand_xyz - hand_xyz), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(hand_xyz - target_hand_xyz) < 0.01:
                self.phase = 1
        elif self.phase == 1:
            # Descend onto the plate
            target_hand_xyz = np.array([plate_xyz[0], plate_xyz[1], 0.05])
            action = np.clip(10.0 * (target_hand_xyz - hand_xyz), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(hand_xyz - target_hand_xyz) < 0.01:
                self.phase = 2
                self.lifted = False
        elif self.phase == 2:
            # Drive the hand to goal height
            target_hand_xyz = np.array([goal_xyz[0], goal_xyz[1], 0.01])
            action = np.clip(10.0 * (target_hand_xyz - hand_xyz), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(hand_xyz - target_hand_xyz) < 0.01 and not self.lifted:
                self.lifted = True
                self.phase = 3
        elif self.phase == 3:
            # Drag the plate to the goal
            target_hand_xyz = np.array([goal_xyz[0], goal_xyz[1], 0.01])
            action = np.clip(10.0 * (target_hand_xyz - hand_xyz), -1, 1)
            action = np.append(action, 0)  # Keep gripper open
            if np.linalg.norm(plate_xyz[:2] - goal_xyz[:2]) < 0.07:
                self.phase = 4  # Success
        else:
            # Success phase, no action
            action = np.zeros(4)

        return action

def make(task):
    return SawyerController()
