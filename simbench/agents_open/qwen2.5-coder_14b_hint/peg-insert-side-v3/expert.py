import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.steps_in_phase = 0
        self.target_z = 0.05
        self.lift_z = 0.25
        self.slide_x = 0.12
        self.slide_y = 0.03
        self.goal_x_offset = 0.25
        self.goal_y_offset = 0.0
        self.goal_z_offset = 0.03
        self.close_steps = 15
        self.close_threshold = 0.05
        self.success_threshold = 0.07

    def reset(self):
        self.phase = 0
        self.steps_in_phase = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Open gripper
            if hand_opening > self.close_threshold:
                return np.array([0, 0, 0, -1])
            else:
                self.phase += 1
                self.steps_in_phase = 0

        elif self.phase == 1:  # Move hand to peg + 0.12 z
            target_xyz = np.array([object1_xyz[0], object1_xyz[1], object1_xyz[2] + 0.12])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            action[3] = 0  # Keep gripper open
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase += 1
                self.steps_in_phase = 0
            return action

        elif self.phase == 2:  # Descend (hand stops near z 0.05)
            if hand_xyz[2] > self.target_z:
                return np.array([0, 0, -1, 0])
            else:
                self.phase += 1
                self.steps_in_phase = 0

        elif self.phase == 3:  # Close gripper
            if self.steps_in_phase < self.close_steps:
                return np.array([0, 0, 0, 1])
            else:
                self.phase += 1
                self.steps_in_phase = 0

        elif self.phase == 4:  # Lift to z 0.25
            if hand_xyz[2] < self.lift_z:
                return np.array([0, 0, 1, 0])
            else:
                self.phase += 1
                self.steps_in_phase = 0

        elif self.phase == 5:  # Move to (goal x + 0.25, goal y, goal z + 0.03)
            target_xyz = np.array([goal_xyz[0] + self.goal_x_offset, goal_xyz[1] + self.goal_y_offset, goal_xyz[2] + self.goal_z_offset])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase += 1
                self.steps_in_phase = 0
            return action

        elif self.phase == 6:  # Slide in -x to (goal x + 0.12, goal y, goal z + 0.03)
            target_xyz = np.array([goal_xyz[0] + self.slide_x, goal_xyz[1] + self.goal_y_offset, goal_xyz[2] + self.goal_z_offset])
            action = np.clip(10.0 * (target_xyz - hand_xyz), -1, 1)
            if np.linalg.norm(target_xyz - hand_xyz) < 0.01:
                self.phase += 1
                self.steps_in_phase = 0
            return action

        elif self.phase == 7:  # Check success
            peg_head_xyz = np.array([object1_xyz[0] - 0.13, object1_xyz[1], object1_xyz[2]])
            distance = np.linalg.norm(peg_head_xyz - goal_xyz)
            if distance < self.success_threshold:
                return np.array([0, 0, 0, 0])  # Success
            else:
                self.phase = 0  # Reset and try again
                self.steps_in_phase = 0

        self.steps_in_phase += 1
        return np.array([0, 0, 0, 0])

def make(task):
    return SawyerController()
