"""Scripted expert for disassemble-v3: grasp the nut's handle and lift it straight off the peg."""
import numpy as np


class Expert:
    def __init__(self, grip_r=0.13, low=0.055, hover=0.10, gain=20.0, close_steps=6, max_sin=0.75):
        self.grip_r, self.low, self.hover, self.gain = grip_r, low, hover, gain
        self.close_steps, self.max_sin = close_steps, max_sin
        self.reset()

    def reset(self):
        self.phase, self.n, self.grip, self.turn = 0, 0, None, None

    def act(self, obs):
        hand, handle, goal = obs[0:3], obs[4:7], obs[36:39]
        peg = goal[:2]
        u = handle[:2] - peg
        th = np.arctan2(u[1], u[0])
        arc = lambda ang, r: peg + r * np.array([np.cos(ang), np.sin(ang)])
        f = -1.0
        if self.phase == 0 and abs(np.sin(th)) > self.max_sin:
            self.phase = 10  # handle lies along the finger axis: turn the nut first
            self.turn = 1.0 if th - np.sign(np.sin(th)) * np.pi / 2 >= 0 else -1.0
        if self.phase == 10:  # hover behind the handle
            p = arc(th - self.turn * 0.5, 0.12)
            tgt = np.array([p[0], p[1], self.hover])
            if np.linalg.norm(hand[:2] - p) < 0.01:
                self.phase = 11
        if self.phase == 11:  # descend beside the handle
            p = arc(th - self.turn * 0.5, 0.12)
            tgt = np.array([p[0], p[1], self.low])
            if hand[2] < self.low + 0.006:
                self.phase = 12
        if self.phase == 12:  # push the handle round the peg
            p = arc(th + self.turn * 0.6, 0.12)
            tgt, f = np.array([p[0], p[1], self.low]), 1.0
            if abs(np.sin(th)) < self.max_sin - 0.15:
                self.phase = 13
        if self.phase == 13:  # back off upward
            tgt = np.array([hand[0], hand[1], self.hover])
            if hand[2] > 0.1:
                self.phase = 0
        if self.phase in (0, 1, 2):
            self.grip = arc(th, self.grip_r)
        if self.phase == 0:
            g = self.grip
            near = np.linalg.norm(hand[:2] - g) < 0.015
            tgt = np.array([g[0], g[1], self.low if near else self.hover])
            if near:
                self.phase = 1
        if self.phase == 1:
            g = self.grip
            tgt = np.array([g[0], g[1], self.low])
            if hand[2] < self.low + 0.006:
                self.phase = 2
        if self.phase == 2:
            g = self.grip
            tgt, f = np.array([g[0], g[1], self.low]), 1.0
            self.n += 1
            if self.n >= self.close_steps:
                self.phase = 3
        if self.phase == 3:
            g = self.grip
            tgt, f = np.array([g[0], g[1], 0.35]), 1.0
        d = np.clip(self.gain * (tgt - hand), -1, 1)
        return np.array([d[0], d[1], d[2], f])


def make(task):
    return Expert()
