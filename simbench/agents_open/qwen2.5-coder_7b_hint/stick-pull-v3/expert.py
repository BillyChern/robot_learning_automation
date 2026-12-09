import numpy as np

class SawyerController:
    def __init__(self):
        self.phase = 0
        self.grasp_steps = 15
        self.grasp_count = 0
        self.lift_height = 0.15
        self.stick_insertion_distance = 0.05
        self.handle_insertion_distance = 0.12
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.grasp_count = 0
        self.goal_reached = False
        return np.zeros(4)

    def act(self, obs):
        hand_xyz = obs[:3]
        stick_xyz = obs[4:7]
        thermos_handle_xyz = obs[11:14]
        goal_xyz = obs[36:39]

        if not self.goal_reached:
            if self.phase == 0:
                # Grasp stick centre
                if self.grasp_count < self.grasp_steps:
                    # Move down and close gripper
                    action = np.array([0, 0, -1, -1])
                    self.grasp_count += 1
                else:
                    # Open gripper and move forward
                    action = np.array([0, 0, 0, 1])
                    self.phase = 1
                    self.grasp_count = 0
            elif self.phase == 1:
                # Lift stick to hand z about 0.15
                if hand_xyz[2] < self.lift_height:
                    action = np.array([0, 0, 1, 0])
                else:
                    action = np.array([0, 0, 0, 1])
                    self.phase = 2
            elif self.phase == 2:
                # Insert stick's +x end into the handle
                if np.linalg.norm(stick_xyz[:2] - thermos_handle_xyz[:2]) > self.stick_insertion_distance:
                    action = np.array([1, 0, 0, 0])
                else:
                    action = np.array([0, 0, 0, 1])
                    self.phase = 3
            elif self.phase == 3:
                # Move hand so the thermos follows to the goal
                if np.linalg.norm(hand_xyz[:2] - goal_xyz[:2]) > self.handle_insertion_distance:
                    action = np.array([1, -1, 0, 0])
                else:
                    action = np.array([0, 0, 0, 0])
                    self.goal_reached = True
        else:
            # Hold the thermos at the goal
            action = np.array([0, 0, 0, 1])

        return action

def make(task):
    return SawyerController()
