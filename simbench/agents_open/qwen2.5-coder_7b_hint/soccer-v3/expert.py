import numpy as np

class PushBallController:
    def __init__(self):
        self.phase = 0
        self.open_phase_steps = 10
        self.descend_phase_steps = 20
        self.close_phase_steps = 15
        self.move_to_goal_steps = 20
        self.stay_closed_steps = 20
        self.goal_reached = False

    def reset(self):
        self.phase = 0
        self.goal_reached = False
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        ball_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        if not self.goal_reached:
            if self.phase == 0:
                # Open phase
                action = np.array([0.0, 0.0, 0.0, -1.0])
                if self.open_phase_steps == 0:
                    self.phase = 1
                    self.open_phase_steps = 10
                else:
                    self.open_phase_steps -= 1
            elif self.phase == 1:
                # Hand to ball + 0.12 z
                action = np.array([ball_xyz[0] - hand_xyz[0], ball_xyz[1] - hand_xyz[1], 0.12, 0.0])
                if np.linalg.norm(action[:3]) < 0.01:
                    self.phase = 2
                    self.descend_phase_steps = 20
            elif self.phase == 2:
                # Descend
                action = np.array([0.0, 0.0, -0.05, 0.0])
                if hand_xyz[2] < 0.05:
                    self.phase = 3
                    self.close_phase_steps = 15
            elif self.phase == 3:
                # Close
                action = np.array([0.0, 0.0, 0.0, -1.0])
                if self.close_phase_steps == 0:
                    self.phase = 4
                    self.move_to_goal_steps = 20
                else:
                    self.close_phase_steps -= 1
            elif self.phase == 4:
                # Move xy to goal
                action = np.array([goal_xyz[0] - hand_xyz[0], goal_xyz[1] - hand_xyz[1], 0.0, 0.0])
                if np.linalg.norm(action[:2]) < 0.01:
                    self.phase = 5
                    self.stay_closed_steps = 20
            elif self.phase == 5:
                # Stay closed
                action = np.array([0.0, 0.0, 0.0, -1.0])
                if self.stay_closed_steps == 0:
                    self.goal_reached = True
                else:
                    self.stay_closed_steps -= 1
        else:
            # Stay closed
            action = np.array([0.0, 0.0, 0.0, -1.0])

        return action

def make(task):
    return PushBallController()
