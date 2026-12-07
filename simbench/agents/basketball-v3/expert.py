"""Scripted expert for basketball-v3: grasp the ball, lift it high, carry it over the hoop and dunk it."""
import numpy as np

GRASP_DZ = 0.025  # hand height above the ball center when grasping
CARRY_Z = 0.32    # ball height while carrying (hoop rim is at 0.25)
DUNK_Z = 0.29     # ball height over the hoop that counts as dunked
KP, KD = 20.0, 20.0


class Expert:
    def reset(self):
        self.phase = 0
        self.t_close = 0

    def act(self, obs):
        hand, ball, hoop = obs[0:3], obs[4:7], obs[36:39]
        a = np.zeros(4)
        if self.phase == 2 and np.linalg.norm(hand - ball) > 0.08:  # dropped it: start over
            self.phase, self.t_close = 0, 0
        if self.phase == 0:  # approach the ball with open fingers
            a[3] = -1
            xy = np.linalg.norm(hand[:2] - ball[:2])
            tgt = np.array([ball[0], ball[1], ball[2] + GRASP_DZ + min(0.1, 2 * xy)])
            if xy < 0.01 and hand[2] < ball[2] + GRASP_DZ + 0.01:
                self.phase = 1
        if self.phase == 1:  # close until the fingers stop moving
            tgt = ball + np.array([0, 0, GRASP_DZ])
            a[3] = 1
            self.t_close += 1
            if self.t_close > 4 and abs(obs[3] - obs[21]) < 0.01:
                self.phase = 2
        if self.phase == 2:  # lift, carry over the hoop, lower into it
            a[3] = 1
            xy = np.linalg.norm(ball[:2] - hoop[:2])
            if ball[2] < CARRY_Z - 0.12 and xy > 0.02:  # rise first: the arm must not get under the hoop
                tgt_ball = np.array([ball[0], ball[1], CARRY_Z])
            elif xy > 0.01:
                tgt_ball = np.array([hoop[0], hoop[1], CARRY_Z])
            else:
                tgt_ball = np.array([hoop[0], hoop[1], DUNK_Z])
            tgt = hand + tgt_ball - ball
        a[:3] = np.clip(KP * (tgt - hand) - KD * (hand - obs[18:21]), -1, 1)
        return a


def make(task):
    return Expert()
