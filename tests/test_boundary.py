"""Boundary semantics across sampling, handoff and learning."""
import dataclasses
import os
import random
import unittest
from unittest import mock

from arl.environment import Process
from arl.fragments import Fragment, Transition, replay
from arl.handoff import Samplers
from arl.learner import TrainState, evaluate, update
from arl.model import Policy
from arl.sampling import Actor
from benchmarks.reference_handoff import Samplers as ReferenceSamplers

GAMMA = 0.97


class RecordingProcess(Process):
    """Environment that records the observations a collector would otherwise drop."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resets = 0
        self.steps = []
        self.reset_observations = []

    def reset(self):
        self.resets += 1
        observation = super().reset()
        self.reset_observations.append(observation)
        return observation

    def step(self, action):
        observation, reward, terminal, truncated = super().step(action)
        self.steps.append((observation, reward, terminal, truncated))
        return observation, reward, terminal, truncated


class LegacyActor(Actor):
    """Pre-fix collector: boundary row carries the reset observation."""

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
            delivered = self.env.reset() if terminal or truncated else nxt
            rows.append(Transition(self.observation, action, reward, delivered,
                                   terminal, truncated, logp))
            self.position += 1
            self.observation, self.hidden = delivered, h
            if terminal or truncated:
                self.episode += 1
                self.position, self.hidden = 0, 0.0
                break
        return Fragment(self.actor, episode, start, policy.version, initial, tuple(rows))


def make_actor(cls=Actor, actor_id=0, seed=23):
    with mock.patch('arl.sampling.Process', RecordingProcess):
        return cls(actor_id, seed)


def sample_episode(actor, policy, length=8):
    """Sample until one complete episode has been observed."""
    fragments, rows = [], []
    while True:
        fragment = actor.sample(policy, length)
        fragments.append(fragment)
        rows.extend(fragment.rows)
        if fragment.rows[-1].terminated or fragment.rows[-1].truncated:
            break
    first = fragments[0]
    whole = Fragment(first.actor, first.episode, first.start, first.version,
                     first.hidden, tuple(rows))
    return fragments, whole


def split_episode(policy, whole, cuts):
    fragments, start, hidden = [], 0, whole.hidden
    for cut in list(cuts) + [len(whole.rows)]:
        fragment = Fragment(whole.actor, whole.episode, start, whole.version,
                            hidden, tuple(whole.rows[start:cut]))
        fragments.append(fragment)
        hidden = replay(policy, fragment)[0][-1]
        start = cut
    return fragments


class BoundaryRows(unittest.TestCase):
    def test_time_limit_keeps_real_final_observation(self):
        policy = Policy()
        actor = make_actor()
        env = actor.env
        while True:
            _, whole = sample_episode(actor, policy)
            final = env.steps[-1]
            if whole.rows[-1].truncated:
                break
        row = whole.rows[-1]
        self.assertEqual(row.next_observation, final[0])
        self.assertTrue(row.truncated and not row.terminated)
        # A reset observation exists too, and may legitimately coincide.
        self.assertEqual(env.resets, 1 + sum(
            r.terminated or r.truncated for r in whole.rows))

    def test_terminal_keeps_real_final_observation(self):
        policy = Policy()
        actor = make_actor()
        env = actor.env
        while True:
            _, whole = sample_episode(actor, policy)
            if whole.rows[-1].terminated:
                break
        self.assertEqual(whole.rows[-1].next_observation, env.steps[-1][0])

    def test_new_episode_starts_at_reset_with_zero_hidden(self):
        policy = Policy()
        actor = make_actor()
        env = actor.env
        while True:
            fragments, whole = sample_episode(actor, policy)
            if whole.rows[-1].truncated:
                break
        before = actor.episode
        nxt = actor.sample(policy, 1)
        self.assertEqual(env.reset_observations[-1], nxt.rows[0].observation)
        self.assertEqual(nxt.hidden, 0.0)
        self.assertEqual(nxt.start, 0)
        self.assertEqual(nxt.episode, before)
        self.assertEqual(nxt.actor, whole.actor)
        self.assertEqual(nxt.version, policy.version)
        self.assertNotEqual(nxt.identity, whole.identity)

    def test_no_environment_history_retained(self):
        policy = Policy()
        actor = make_actor()
        env = actor.env
        rows = 0
        for _ in range(6):
            _, whole = sample_episode(actor, policy)
            rows += len(whole.rows)
        self.assertEqual(rows, len(env.steps))
        self.assertEqual(set(vars(actor)),
                         {'actor', 'env', 'rng', 'observation', 'hidden',
                          'episode', 'position'})
        self.assertFalse(any(isinstance(value, (list, tuple))
                             for value in vars(actor).values()))

    def test_reset_count_and_random_stream_match_legacy_logic(self):
        policy = Policy()
        new = make_actor()
        old = make_actor(LegacyActor)
        for _ in range(12):
            new.sample(policy, 8)
            old.sample(policy, 8)
        self.assertEqual(new.env.resets, old.env.resets)
        self.assertEqual(new.env.rng.getstate(), old.env.rng.getstate())
        self.assertEqual(new.rng.getstate(), old.rng.getstate())
        self.assertEqual((new.episode, new.position), (old.episode, old.position))
        self.assertEqual(new.observation, old.observation)
        self.assertEqual(new.hidden, old.hidden)


class Targets(unittest.TestCase):
    def test_terminal_target_independent_of_any_successor(self):
        policy = Policy()
        actor = make_actor()
        while True:
            _, whole = sample_episode(actor, policy)
            if whole.rows[-1].terminated:
                break
        base = evaluate(policy, whole)
        rows = list(whole.rows)
        for successor in (-1.0, 1.0, 1e6):
            rows[-1] = dataclasses.replace(rows[-1], next_observation=successor)
            changed = Fragment(whole.actor, whole.episode, whole.start,
                               whole.version, whole.hidden, tuple(rows))
            result = evaluate(policy, changed)
            self.assertEqual(result.targets, base.targets)
            self.assertEqual(result.advantages, base.advantages)
            self.assertEqual(result.targets[-1], rows[-1].reward)

    def test_truncation_bootstraps_from_final_observation(self):
        policy = Policy()
        actor = make_actor()
        env = actor.env
        while True:
            _, whole = sample_episode(actor, policy)
            if whole.rows[-1].truncated:
                break
        row = whole.rows[-1]
        hidden = replay(policy, whole)[0][-1]
        final_value = policy.forward(row.next_observation, hidden)[2]
        reset_value = policy.forward(env.reset_observations[-1], hidden)[2]
        target = evaluate(policy, whole).targets[-1]
        self.assertAlmostEqual(target, row.reward + GAMMA * final_value, places=12)
        if row.next_observation != env.reset_observations[-1]:
            self.assertNotAlmostEqual(target,
                                      row.reward + GAMMA * reset_value, places=12)

    def test_time_limit_exactly_at_fragment_end(self):
        policy = Policy()
        actor = make_actor()
        env = actor.env
        fragment = actor.sample(policy, 13)
        self.assertEqual(len(fragment.rows), 13)
        self.assertTrue(fragment.rows[-1].truncated)
        row = fragment.rows[-1]
        self.assertEqual(row.next_observation, env.steps[-1][0])
        hidden = replay(policy, fragment)[0][-1]
        expected = row.reward + GAMMA * policy.forward(row.next_observation, hidden)[2]
        self.assertAlmostEqual(evaluate(policy, fragment).targets[-1], expected,
                               places=12)
        # And the next episode still starts from the reset observation.
        nxt = actor.sample(policy, 1)
        self.assertEqual(nxt.rows[0].observation, env.reset_observations[-1])
        self.assertEqual((nxt.start, nxt.episode, nxt.hidden),
                         (0, fragment.episode + 1, 0.0))

    def test_whole_episode_and_any_legal_split_agree_on_last_target(self):
        policy = Policy()
        rng = random.Random(23)
        checked = {'truncated': 0, 'terminated': 0}
        worst = 0.0
        for actor_id in range(8):
            actor = make_actor(actor_id=actor_id)
            for _ in range(5):
                _, whole = sample_episode(actor, policy)
                expected = evaluate(policy, whole).targets[-1]
                kind = 'truncated' if whole.rows[-1].truncated else 'terminated'
                checked[kind] += 1
                n = len(whole.rows)
                candidates = [tuple(range(1, n))] if 2 <= n <= 5 else []
                for _ in range(6):
                    population = range(1, n)
                    size = rng.randint(1, max(1, n - 1))
                    candidates.append(tuple(sorted(rng.sample(population, size))) if n > 1 else ())
                for cuts in candidates:
                    fragments = split_episode(policy, whole, cuts)
                    actual = evaluate(policy, fragments[-1]).targets[-1]
                    worst = max(worst, abs(actual - expected))
        self.assertGreater(checked['truncated'], 0)
        self.assertGreater(checked['terminated'], 0)
        self.assertLessEqual(worst, 1e-12)

    def test_interior_cut_keeps_fragment_local_target(self):
        policy = Policy()
        actor = make_actor()
        while True:
            fragments, whole = sample_episode(actor, policy)
            if len(whole.rows) >= 4 and not (whole.rows[-1].terminated or
                                             whole.rows[-2].terminated):
                break
        first = split_episode(policy, whole, [2])[0]
        row = first.rows[-1]
        hidden = replay(policy, first)[0][-1]
        local = row.reward + GAMMA * policy.forward(row.next_observation, hidden)[2]
        self.assertAlmostEqual(evaluate(policy, first).targets[-1], local, places=12)

    def test_changing_last_fix_does_not_touch_other_episode_data(self):
        policy = Policy(3)
        new = make_actor()
        old = make_actor(LegacyActor)
        for _ in range(10):
            a = new.sample(policy, 8)
            b = old.sample(policy, 8)
            self.assertEqual(a.identity, b.identity)
            self.assertEqual(a.version, b.version)
            self.assertEqual(a.hidden, b.hidden)
            self.assertEqual([r.observation for r in a.rows],
                             [r.observation for r in b.rows])
            self.assertEqual([r.action for r in a.rows],
                             [r.action for r in b.rows])
            self.assertEqual([r.reward for r in a.rows],
                             [r.reward for r in b.rows])
            self.assertEqual([r.terminated for r in a.rows],
                             [r.terminated for r in b.rows])
            self.assertEqual([r.truncated for r in a.rows],
                             [r.truncated for r in b.rows])
            self.assertEqual([r.behavior_logp for r in a.rows],
                             [r.behavior_logp for r in b.rows])


class Handoff(unittest.TestCase):
    def test_boundary_rows_cross_real_process_boundary(self):
        policy = Policy()
        actors, rounds = 4, 3
        received = []
        with Samplers(actors, rounds, 8, capacity=4, timeout=60) as sampling:
            for _ in range(rounds):
                sampling.dispatch(policy)
                received.append(sorted([sampling.receive() for _ in range(actors)],
                                       key=lambda f: f.identity))
            pids = sampling.pids
        self.assertEqual(len(pids), actors)
        self.assertNotIn(os.getpid(), pids)

        local = [make_actor(actor_id=i) for i in range(actors)]
        expected = []
        for _ in range(rounds):
            expected.append(sorted([local[i].sample(policy, 8) for i in range(actors)],
                                   key=lambda f: f.identity))
        for got, want in zip(received, expected):
            self.assertEqual([f.identity for f in got], [f.identity for f in want])
            self.assertEqual([f.rows for f in got], [f.rows for f in want])
        boundaries = [f for batch in received for f in batch
                      if f.rows[-1].terminated or f.rows[-1].truncated]
        self.assertTrue(boundaries)
        for fragment in boundaries:
            target = evaluate(policy, fragment).targets[-1]
            if fragment.rows[-1].terminated:
                self.assertEqual(target, fragment.rows[-1].reward)

    def test_reference_and_production_handoff_produce_identical_training(self):
        policy = Policy()
        configurations = ((2, 3, 8, 4),)
        results = {}
        for cls in (Samplers, ReferenceSamplers):
            state = TrainState()
            identities, rows = [], []
            with cls(2, 3, 8, capacity=4, timeout=60) as sampling:
                for _ in range(3):
                    sampling.dispatch(policy)
                    batch = sorted([sampling.receive() for _ in range(2)],
                                   key=lambda f: f.identity)
                    identities.extend(f.identity for f in batch)
                    rows.extend(f.rows for f in batch)
                    state, _ = update(state, batch)
            results[cls.__module__] = (identities, rows, state.policy,
                                       state.momentum)
        production = results['arl.handoff']
        reference = results['benchmarks.reference_handoff']
        self.assertEqual(production, reference)


if __name__ == '__main__':
    unittest.main()
