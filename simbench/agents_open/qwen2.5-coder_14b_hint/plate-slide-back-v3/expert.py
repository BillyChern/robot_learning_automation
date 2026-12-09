import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.target_z = 0.10
        self.resting_z = 0.05
        self.drag_z = 0.01
        self.goal_tolerance = 0.07
        self.steps_in_drag = 0
        self.max_drag_steps = 100

    def reset(self):
        self.phase = 0
        self.steps_in_drag = 0

    def act(self, obs):
        hand_xyz = obs[:3]
        hand_opening = obs[3]
        plate_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if self.phase == 0:  # Move hand to plate height
            target_hand_xyz = np.array([plate_xyz[0], plate_xyz[1], self.target_z])
            action = self.calculate_action(hand_xyz, target_hand_xyz, hand_opening)
            if np.linalg.norm(hand_xyz - target_hand_xyz) < 0.01:
                self.phase = 1
        elif self.phase == 1:  # Descend onto the plate
            target_hand_xyz = np.array([plate_xyz[0], plate_xyz[1], self.resting_z])
            action = self.calculate_action(hand_xyz, target_hand_xyz, hand_opening)
            if np.linalg.norm(hand_xyz - target_hand_xyz) < 0.01:
                self.phase = 2
        elif self.phase == 2:  # Drag the plate to the goal
            target_hand_xyz = np.array([goal_xyz[0], goal_xyz[1], self.drag_z])
            action = self.calculate_action(hand_xyz, target_hand_xyz, hand_opening)
            self.steps_in_drag += 1
            if self.steps_in_drag >= self.max_drag_steps or np.linalg.norm(plate_xyz[:2] - goal_xyz[:2]) < self.goal_tolerance:
                self.phase = 3
        elif self.phase == 3:  # Final position adjustment
            target_hand_xyz = np.array([goal_xyz[0], goal_xyz[1], self.drag_z])
            action = self.calculate_action(hand_xyz, target_hand_xyz, hand_opening)
            if np.linalg.norm(plate_xyz[:2] - goal_xyz[:2]) < self.goal_tolerance:
                self.phase = 4
        elif self.phase == 4:  # Close gripper and finish
            action = np.array([0, 0, 0, -1])
        else:
            action = np.array([0, 0, 0, 0])

        return action

    def calculate_action(self, hand_xyz, target_hand_xyz, hand_opening):
        dx = np.clip(10.0 * (target_hand_xyz[0] - hand_xyz[0]), -1, 1)
        dy = np.clip(10.0 * (target_hand_xyz[1] - hand_xyz[1]), -1, 1)
        dz = np.clip(10.0 * (target_hand_xyz[2] - hand_xyz[2]), -1, 1)
        de = 0 if hand_opening < 0.5 else -1
        return np.array([dx, dy, dz, de])

def make(task):
    return SawyerController()
