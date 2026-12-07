import numpy as np

class SawyerPickAndPlaceController:
    def __init__(self):
        self.grasp_threshold = 0.01
        self.pick_threshold = 0.01
        self.place_threshold = 0.01
        self.close_loop_threshold = 0.01
        self.close_loop_count = 0
        self.close_loop_max_count = 50

    def reset(self):
        self.close_loop_count = 0
        return np.array([0.0, 0.0, 0.0, 0.0])

    def act(self, obs):
        hand_xyz = obs[:3]
        object1_xyz = obs[4:7]
        goal_xyz = obs[36:39]

        # Calculate the distance to the object
        object_distance = np.linalg.norm(object1_xyz - hand_xyz)

        # Calculate the distance to the goal
        goal_distance = np.linalg.norm(goal_xyz - hand_xyz)

        # Grasp the object if it is close enough
        if object_distance < self.grasp_threshold:
            return np.array([0.0, 0.0, 0.0, -1.0])  # Close the gripper

        # Move towards the object if it is far enough
        if object_distance > self.pick_threshold:
            return np.clip(10.0 * (object1_xyz - hand_xyz), -1, 1)

        # Move towards the goal if the object is grasped
        if object_distance < self.grasp_threshold and goal_distance > self.place_threshold:
            return np.clip(10.0 * (goal_xyz - hand_xyz), -1, 1)

        # Hold the object at the goal if it is close enough
        if object_distance < self.grasp_threshold and goal_distance < self.place_threshold:
            return np.array([0.0, 0.0, 0.0, 0.0])

        # Close loop to ensure the object is held at the goal
        if self.close_loop_count < self.close_loop_max_count:
            self.close_loop_count += 1
            return np.array([0.0, 0.0, 0.0, 0.0])
        else:
            return np.array([0.0, 0.0, 0.0, 0.0])

def make(task):
    return SawyerPickAndPlaceController()
