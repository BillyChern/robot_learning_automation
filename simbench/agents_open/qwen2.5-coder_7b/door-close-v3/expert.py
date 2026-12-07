import numpy as np

class DoorCloser:
    def __init__(self):
        self.target_gripper_opening = 0.0
        self.target_gripper_position = np.array([0.254, 0.692, 0.15])
        self.target_gripper_position_prev = np.array([0.254, 0.692, 0.15])
        self.target_gripper_position_error = np.array([0.0, 0.0, 0.0])
        self.target_gripper_position_error_prev = np.array([0.0, 0.0, 0.0])
        self.target_gripper_position_error_integral = np.array([0.0, 0.0, 0.0])
        self.target_gripper_position_error_derivative = np.array([0.0, 0.0, 0.0])
        self.kp = 1.0
        self.ki = 0.1
        self.kd = 0.01

    def reset(self):
        self.target_gripper_opening = 0.0
        self.target_gripper_position = np.array([0.254, 0.692, 0.15])
        self.target_gripper_position_prev = np.array([0.254, 0.692, 0.15])
        self.target_gripper_position_error = np.array([0.0, 0.0, 0.0])
        self.target_gripper_position_error_prev = np.array([0.0, 0.0, 0.0])
        self.target_gripper_position_error_integral = np.array([0.0, 0.0, 0.0])
        self.target_gripper_position_error_derivative = np.array([0.0, 0.0, 0.0])

    def act(self, obs):
        gripper_opening = obs[3]
        gripper_position = obs[0:3]
        goal_position = obs[36:39]

        # Calculate the error
        self.target_gripper_position_error = goal_position - gripper_position
        self.target_gripper_position_error_integral += self.target_gripper_position_error
        self.target_gripper_position_error_derivative = self.target_gripper_position_error - self.target_gripper_position_error_prev
        self.target_gripper_position_error_prev = self.target_gripper_position_error

        # Calculate the control signal
        control_signal = self.kp * self.target_gripper_position_error + self.ki * self.target_gripper_position_error_integral + self.kd * self.target_gripper_position_error_derivative

        # Clamp the control signal
        control_signal = np.clip(control_signal, -1, 1)

        # Set the gripper opening to close
        control_signal[3] = -1.0

        return control_signal

def make(task):
    return DoorCloser()
