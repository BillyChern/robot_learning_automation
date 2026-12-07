import numpy as np

class BlockPushController:
    def __init__(self):
        self.target_height = 0.05  # Target height above the table for the block
        self.gripper_closed = False
        self.block_moved = False

    def reset(self):
        self.gripper_closed = False
        self.block_moved = False

    def act(self, obs):
        hand_pos = obs[:3]
        hand_opening = obs[3]
        block_pos = obs[4:7]
        goal_pos = obs[36:39]

        # Calculate the direction to the goal
        direction_to_goal = goal_pos - block_pos

        # Move the gripper to the block's height
        if hand_pos[2] < self.target_height:
            action = np.array([0, 0, 1, 0])
        else:
            # Move the gripper towards the block
            if hand_opening > 0.5 and not self.gripper_closed:
                action = np.array([block_pos[0] - hand_pos[0], block_pos[1] - hand_pos[1], 0, -1])
                if np.linalg.norm(action[:3]) < 0.01:
                    self.gripper_closed = True
            else:
                # Move the block towards the goal
                if self.gripper_closed and not self.block_moved:
                    action = np.array([direction_to_goal[0], direction_to_goal[1], 0, 0])
                    if np.linalg.norm(action[:2]) < 0.01:
                        self.block_moved = True
                else:
                    # Lift the block slightly
                    action = np.array([0, 0, 0.01, 0])

        # Clip the action to the valid range
        action = np.clip(action, -1, 1)
        return action

def make(task):
    return BlockPushController()
