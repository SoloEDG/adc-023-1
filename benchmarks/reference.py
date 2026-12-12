"""Same-semantics collectors used as the boundary reference.

``ReferenceActor`` is the literal "save the true final observation separately
while sampling" implementation.  Its transitions keep the legacy delivered
reset observation in ``next_observation`` and every episode boundary is recorded
in an auxiliary table that the learner-side repair step has to carry through the
handoff and re-inject before target construction.  ``arl.sampling.Actor`` folds
the same value into the existing transition field instead, so the benchmark
compares two collectors that produce identical semantics but differ in the
bookkeeping needed after a time-limit boundary.
"""
import random

from arl.environment import Process
from arl.fragments import Fragment, Transition


class ReferenceActor:
    def __init__(self, actor, seed=23):
        self.actor = actor
        self.env = Process(seed + actor)
        self.rng = random.Random(seed + 1000 + actor)
        self.observation = self.env.reset()
        self.hidden = 0.0
        self.episode = 0
        self.position = 0
        self.resets = 1
        self.final_observations = {}

    def sample(self, policy, length=8):
        if length < 1:
            raise ValueError('positive length required')
        start, initial, episode = self.position, self.hidden, self.episode
        rows = []
        for _ in range(length):
            h, p, _ = policy.forward(self.observation, self.hidden)
            action = int(self.rng.random() < p)
            _, logp, _ = policy.logp(self.observation, self.hidden, action)
            nxt, reward, terminal, truncated = self.env.step(action)
            # Delivered value follows the legacy auto-reset convention; the
            # real final observation is kept out of band.
            delivered = self.env.reset() if terminal or truncated else nxt
            rows.append(Transition(self.observation, action, reward, delivered,
                                   terminal, truncated, logp))
            self.position += 1
            if terminal or truncated:
                self.final_observations[(episode, self.position - 1)] = nxt
                self.resets += 1
                self.observation = delivered
                self.episode += 1
                self.position, self.hidden = 0, 0.0
                break
            self.observation, self.hidden = nxt, h
        return Fragment(self.actor, episode, start, policy.version, initial, tuple(rows))


def boundary_finals(fragment, finals):
    """Entries of the auxiliary table that belong to this fragment."""
    last = len(fragment.rows) - 1
    if not (fragment.rows[last].terminated or fragment.rows[last].truncated):
        return ()
    key = (fragment.episode, fragment.start + last)
    return ((key, finals[key]),)


def repair(fragment, finals):
    """Re-inject separately stored final observations before learning."""
    rows = list(fragment.rows)
    replacement = dict(finals)
    for i, row in enumerate(rows):
        if row.terminated or row.truncated:
            key = (fragment.episode, fragment.start + i)
            rows[i] = Transition(row.observation, row.action, row.reward,
                                 replacement[key], row.terminated,
                                 row.truncated, row.behavior_logp)
    return Fragment(fragment.actor, fragment.episode, fragment.start,
                    fragment.version, fragment.hidden, tuple(rows))
