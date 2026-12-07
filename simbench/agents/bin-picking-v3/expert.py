"""Scripted expert for bin-picking-v3: grasp the cube in the start bin, lift over the walls, carry and lower into the goal bin."""
import numpy as np

GRASP_Z = 0.07    # lowest hand height (mocap limit); pads straddle the cube
CARRY_Z = 0.12    # cube carry height
CLEAR_Z = 0.095   # cube height that clears the bin walls
KP, KD = 20.0, 20.0
PRE_OPEN = 0.75   # finger opening during approach (1 = fully open)


class Expert:
    def reset(self):
        self.phase = 0
        self.t_close = 0

    def act(self, obs):
        hand, obj, goal = obs[0:3], obs[4:7], obs[36:39]
        a = np.zeros(4)
        start_bin = np.array([-goal[0], goal[1]])  # the start bin mirrors the goal bin
        d = start_bin - obj[:2]
        g = obj[:2] + np.where(np.abs(d) > 0.045, np.clip(d, -0.005, 0.005), 0.0)  # grasp slightly off a nearby wall
        if self.phase == 2 and np.linalg.norm(hand - obj) > 0.08:  # dropped it: start over
            self.phase, self.t_close = 0, 0
        if self.phase == 0:  # approach from above with open fingers
            a[3] = np.clip(10 * (obs[3] - PRE_OPEN) + 30 * (obs[3] - obs[21]), -1, 1)  # narrowed so the fingers fit between cube and bin wall
            xy = np.linalg.norm(hand[:2] - g)
            z = GRASP_Z + min(0.1, 2 * xy)
            tgt = np.array([g[0], g[1], z])
            if xy < 0.01 and hand[2] < GRASP_Z + 0.01:
                self.phase = 1
        if self.phase == 1:  # close until the fingers stop moving
            tgt = np.array([g[0], g[1], GRASP_Z])
            a[3] = 1
            self.t_close += 1
            if self.t_close > 4 and abs(obs[3] - obs[21]) < 0.01:
                self.phase = 2
        if self.phase == 2:  # lift, carry over the goal bin, lower
            a[3] = 1
            off = hand - obj
            xy = np.linalg.norm(obj[:2] - goal[:2])
            if obj[2] < CLEAR_Z and xy > 0.05:  # still inside the start bin: go up first
                tgt_obj = np.array([obj[0], obj[1], CARRY_Z])
            elif xy > 0.04:
                tgt_obj = np.array([goal[0], goal[1], CARRY_Z])
            else:  # inside the goal bin footprint: lower straight down
                tgt_obj = np.array([goal[0], goal[1], 0.04])
            tgt = tgt_obj + off
        a[:3] = np.clip(KP * (tgt - hand) - KD * (hand - obs[18:21]), -1, 1)
        return a


def make(task):
    return Expert()
