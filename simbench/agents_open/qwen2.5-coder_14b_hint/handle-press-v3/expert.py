import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.171  # Initial target z for moving to the handle
        self.goal_z = 0.075    # Target z for pressing the handle

    def reset(self):
        self.phase = 0
        self.target_z = 0.171
        self.goal_z = 0.075

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        object1_quat = obs[7:11]
        object2_xyz = obs[11:15]
        object2_quat = obs[15:19]
        goal_xyz = obs[36:39]

        # Calculate the direction vector from hand to object1 (handle)
        direction = object1_xyz - hand_xyz

        # Phase 0: Move hand to the handle height (z = 0.171)
        if self.phase == 0:
            if abs(hand_xyz[2] - self.target_z) < 0.01:
                self.phase = 1
            else:
                direction[2] = np.clip(10.0 * (self.target_z - hand_xyz[2]), -1, 1)
                direction[0] = np.clip(10.0 * (object1_xyz[0] - hand_xyz[0]), -1, 1)
                direction[1] = np.clip(10.0 * (object1_xyz[1] - hand_xyz[1]), -1, 1)

        # Phase 1: Move hand to the goal height (z = 0.075)
        if self.phase == 1:
            if abs(hand_xyz[2] - self.goal_z) < 0.01:
                self.phase = 2
            else:
                direction[2] = np.clip(10.0 * (self.goal_z - hand_xyz[2]), -1, 1)
                direction[0] = np.clip(10.0 * (goal_xyz[0] - hand_xyz[0]), -1, 1)
                direction[1] = np.clip(10.0 * (goal_xyz[1] - hand_xyz[1]), -1, 1)

        # Phase 2: Close the gripper
        if self.phase == 2:
            direction = np.array([0, 0, 0])
            finger_effort = 1.0  # Close the gripper
        else:
            finger_effort = 0.0  # Keep the gripper open

        return np.array([direction[0], direction[1], direction[2], finger_effort])

def make(task):
    return SawyerController()
