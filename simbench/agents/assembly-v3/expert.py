"""Scripted expert for assembly-v3: grasp the nut by its handle, carry the ring over the peg, lower it on."""
import numpy as np

GRASP_DZ = 0.03   # hand height above the handle site when grasping
LIFT_Z = 0.14     # ring center height that clears the peg top
KP, KD = 20.0, 20.0


def quat_rot(q, v):
    """Rotate vector v by unit quaternion q = (w, x, y, z)."""
    w, u = q[0], np.asarray(q[1:])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


class Expert:
    def reset(self):
        self.phase = 0
        self.t_close = 0

    def act(self, obs):
        hand, handle, quat, peg = obs[0:3], obs[4:7], obs[7:11], obs[36:39]
        ring = handle + quat_rot(quat, np.array([0.0, 0.13, 0.0]))  # ring center from the handle site
        a = np.zeros(4)
        if self.phase == 2 and np.linalg.norm(hand[:2] - handle[:2]) > 0.06:  # lost it: start over
            self.phase, self.t_close = 0, 0
        if self.phase == 0:  # approach the handle with open fingers
            a[3] = -1
            xy = np.linalg.norm(hand[:2] - handle[:2])
            tgt = np.array([handle[0], handle[1], handle[2] + GRASP_DZ + min(0.1, 2 * xy)])
            if xy < 0.01 and hand[2] < handle[2] + GRASP_DZ + 0.01:
                self.phase = 1
        if self.phase == 1:  # close until the fingers stop moving
            tgt = handle + np.array([0, 0, GRASP_DZ])
            a[3] = 1
            self.t_close += 1
            if self.t_close > 4 and abs(obs[3] - obs[21]) < 0.01:
                self.phase = 2
        if self.phase == 2:  # lift, move the ring over the peg, lower
            a[3] = 1
            xy = np.linalg.norm(ring[:2] - peg[:2])
            if ring[2] < 0.06:  # break contact with the table before moving sideways
                tgt_ring = np.array([ring[0], ring[1], LIFT_Z])
            elif xy > 0.008:
                tgt_ring = np.array([peg[0], peg[1], LIFT_Z])
            else:
                tgt_ring = np.array([peg[0], peg[1], peg[2] - 0.06])
            tgt = hand + tgt_ring - ring
        a[:3] = np.clip(KP * (tgt - hand) - KD * (hand - obs[18:21]), -1, 1)
        return a


def make(task):
    return Expert()
