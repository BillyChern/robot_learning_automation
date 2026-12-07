import numpy as np

class SawyerButtonPressController:
    def __init__(self):
        self.target_z = 0.115  # Height of the button
        self.target_x = 0.0    # Initial target x position
        self.target_y = 0.771  # Initial target y position
        self.gripper_open = 1.0
        self.gripper_close = 0.0
        self.step_count = 0
        self.max_steps = 500

    def reset(self):
        self.step_count = 0
        self.target_x = 0.0    # Reset target x position
        self.target_y = 0.771  # Reset target y position
        self.gripper_open = 1.0
        self.gripper_close = 0.0

    def act(self, obs):
        self.step_count += 1

        # Extract current hand position
        hand_x, hand_y, hand_z = obs[:3]

        # Calculate the direction vector to the target
        dx = self.target_x - hand_x
        dy = self.target_y - hand_y
        dz = self.target_z - hand_z

        # Normalize the direction vector
        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        if distance > 0:
            dx /= distance
            dy /= distance
            dz /= distance

        # Scale the direction vector to a reasonable movement speed
        movement_speed = 0.05  # Adjust this value to control the speed
        dx *= movement_speed
        dy *= movement_speed
        dz *= movement_speed

        # Move the gripper towards the target
        action = np.array([dx, dy, dz, self.gripper_open])

        # Check if the gripper is close enough to the target
        if distance < 0.02:
            self.gripper_open = self.gripper_close  # Close the gripper

        # Check if the gripper is closed and the button is pressed
        if self.gripper_open == self.gripper_close and distance < 0.01:
            self.target_x = 0.0    # Reset target x position
            self.target_y = 0.771  # Reset target y position

        # Check if the maximum number of steps is reached
        if self.step_count >= self.max_steps:
            self.reset()

        return action

def make(task):
    return SawyerButtonPressController()
