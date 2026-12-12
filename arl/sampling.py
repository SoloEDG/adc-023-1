"""One actor pins a policy for each fragment; episode memory survives cuts."""
import random
from .environment import Process
from .fragments import Fragment, Transition

class Actor:
    def __init__(self, actor, seed=23):
        self.actor = actor
        self.env = Process(seed + actor)
        self.rng = random.Random(seed + 1000 + actor)
        self.observation = self.env.reset()
        self.hidden = 0.0
        self.episode = 0
        self.position = 0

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
            # The row always carries the observation produced by this step.  At
            # an episode boundary that is the real final observation, which is
            # what value estimation needs.  The auto-reset observation seeds the
            # next episode only; it is never used as a successor of the old one.
            rows.append(Transition(self.observation, action, reward, nxt, terminal, truncated, logp))
            self.position += 1
            if terminal or truncated:
                self.observation = self.env.reset()
                self.episode += 1
                self.position, self.hidden = 0, 0.0
                break
            self.observation, self.hidden = nxt, h
        return Fragment(self.actor, episode, start, policy.version, initial, tuple(rows))
