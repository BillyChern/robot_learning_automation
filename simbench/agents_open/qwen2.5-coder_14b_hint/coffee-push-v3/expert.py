import numpy as np

class SawyerPushController:
    def __init__(self):
        self.phase = 'open'
        self.steps = 0
        self.target_z = 0.0
        self.goal_reached = False

    def reset(self):
        self.phase = 'open'
        self.steps = 0
        self.target_z = 0.0
        self.goal_reached = False

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        mug_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 'open':
            if hand_opening > 0.9:
                self.phase = 'move_to_mug'
                self.target_z = mug_xyz[2] + 0.12
            return np.array([0, 0, 0, -1])  # Open the gripper

        elif self.phase == 'move_to_mug':
            dx = np.clip(10.0 * (mug_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (mug_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm(hand_xyz[:2] - mug_xyz[:2]) < 0.02 and np.abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 'descend'
                self.target_z = mug_xyz[2] + 0.03
            return np.array([dx, dy, dz, 0])

        elif self.phase == 'descend':
            dx = np.clip(10.0 * (mug_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (mug_xyz[1] - hand_xyz[1]), -1, 1)
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.linalg.norm(hand_xyz[:2] - mug_xyz[:2]) < 0.02 and np.abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 'close'
                self.steps = 0
            return np.array([dx, dy, dz, 0])

        elif self.phase == 'close':
            if self.steps < 15:
                self.steps += 1
                return np.array([0, 0, 0, 1])  # Close the gripper
            else:
                self.phase = 'hold'
                self.target_z = 0.05
            return np.array([0, 0, 0, 0])

        elif self.phase == 'hold':
            dz = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
            if np.abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 'move_to_goal'
            return np.array([0, 0, dz, 0])

        elif self.phase == 'move_to_goal':
            dx = np.clip(10.0 * (goal_xyz[0] - hand_xyz[0]), -1, 1)
            dy = np.clip(10.0 * (goal_xyz[1] - hand_xyz[1]), -1, 1)
            if np.linalg.norm(hand_xyz[:2] - goal_xyz[:2]) < 0.07:
                self.goal_reached = True
            return np.array([dx, dy, 0, 0])

        return np.array([0, 0, 0, 0])

def make(task):
    return SawyerPushController()
