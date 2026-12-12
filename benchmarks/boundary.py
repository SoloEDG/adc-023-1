"""Boundary-semantics benchmark: in-band final observation vs separate table.

Protocol follows the documented benchmark: fixed seed 23, 32 actors with 16
fragments of at most 8 steps, prebuilt inputs, one warm-up update, five timed
updates and a separate tracemalloc run.  Both sides produce the same learning
semantics; the reference persists the true final observation of every episode
boundary in a separate table and re-injects it before target construction, while
the production collector writes that observation into the transition the sampler
already delivers.

The real spawned handoff is also exercised: sampler subprocesses collect with
each collector, the learner consumes the results in the parent, and identities,
rows, policy parameters and momentum must agree at the bit level.  That
integration check is reported separately from the update-only timing and memory
scope.
"""
import json
import platform
import statistics
import time
import tracemalloc

from arl.handoff import Samplers as ProductionSamplers
from arl.learner import TrainState, update
from arl.model import Policy
from arl.publication import Publisher
from arl.sampling import Actor
from benchmarks.reference import ReferenceActor, boundary_finals, repair
from benchmarks.reference_handoff import Samplers as ReferenceSamplers

SEED = 23
ACTORS = 32
FRAGMENTS = 16
LENGTH = 8
POLICY = Policy()


def collect(cls):
    fragments, boundaries = [], []
    actors = [cls(i) for i in range(ACTORS)]
    for actor in actors:
        for _ in range(FRAGMENTS):
            fragment = actor.sample(POLICY, LENGTH)
            fragments.append(fragment)
            boundaries.append(boundary_finals(fragment, actor.final_observations)
                              if isinstance(actor, ReferenceActor) else ())
    return tuple(fragments), tuple(boundaries)


def reference_update(state, fragments, boundaries):
    batch = [repair(f, t) if t else f for f, t in zip(fragments, boundaries)]
    return update(state, batch)


def production_update(state, fragments, boundaries):
    return update(state, fragments)


def timed(run, fragments, boundaries):
    state = TrainState()
    run(state, fragments, boundaries)
    samples = []
    out = None
    for _ in range(5):
        start = time.perf_counter()
        out = run(state, fragments, boundaries)
        samples.append(time.perf_counter() - start)
    return samples, out


def peak(run, fragments, boundaries):
    state = TrainState()
    tracemalloc.start()
    out = run(state, fragments, boundaries)
    current, high = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return high, current, out


def summarize(name, run, fragments, boundaries):
    samples, out = timed(run, fragments, boundaries)
    high, current, ticked = peak(run, fragments, boundaries)
    transitions = sum(len(f.rows) for f in fragments)
    extra = sum(len(table) for table in boundaries)
    assert out[0] == ticked[0]
    return {
        'collector': name,
        'seed': SEED,
        'actors': ACTORS,
        'fragments_per_actor': FRAGMENTS,
        'max_length': LENGTH,
        'fragments': len(fragments),
        'transitions': transitions,
        'extra_retained_transitions': extra,
        'boundary_rows': sum(bool(f.rows[-1].terminated or f.rows[-1].truncated)
                             for f in fragments),
        'seconds': samples,
        'median_seconds': statistics.median(samples),
        'traced_peak_bytes': high,
        'tracked_current_bytes': current,
        'theta': out[0].policy.theta,
        'reset_calls_model': ACTORS + sum(
            bool(f.rows[-1].terminated or f.rows[-1].truncated) for f in fragments),
    }


def integration():
    """Actual spawn-process handoff at benchmark scale for each collector.

    Sampler subprocesses collect, the parent learner updates, and identities,
    rows, policy parameters and momentum must agree exactly between the
    production collector and the separate-table reference.
    """
    outcomes = {}
    for cls in (ProductionSamplers, ReferenceSamplers):
        state = TrainState()
        publication = Publisher(state.policy)
        identities, rows = [], []
        with cls(ACTORS, FRAGMENTS, LENGTH, capacity=4, timeout=60) as sampling:
            for _ in range(FRAGMENTS):
                sampling.dispatch(publication.snapshot())
                batch = sorted([sampling.receive() for _ in range(ACTORS)],
                               key=lambda fragment: fragment.identity)
                identities.extend(f.identity for f in batch)
                rows.extend(f.rows for f in batch)
                state, _ = update(state, batch)
                publication.publish(state.policy)
            pids = sorted(sampling.pids)
        outcomes[cls.__module__] = {
            'identities': identities,
            'rows': rows,
            'theta': state.policy.theta,
            'momentum': state.momentum,
            'sampler_pids': pids,
        }
    production = outcomes['arl.handoff']
    reference = outcomes['benchmarks.reference_handoff']
    return {
        'actors': ACTORS,
        'rounds': FRAGMENTS,
        'max_length': LENGTH,
        'fragments_per_collector': len(production['identities']),
        'production_pids': len(production['sampler_pids']),
        'reference_pids': len(reference['sampler_pids']),
        'identities_equal': production['identities'] == reference['identities'],
        'rows_equal': production['rows'] == reference['rows'],
        'theta_equal': production['theta'] == reference['theta'],
        'momentum_equal': production['momentum'] == reference['momentum'],
    }


def main():
    production_fragments, production_boundaries = collect(Actor)
    reference_fragments, reference_boundaries = collect(ReferenceActor)
    production = summarize('final_observation_in_transition',
                           production_update,
                           production_fragments, production_boundaries)
    reference = summarize('separate_final_observation_table',
                          reference_update,
                          reference_fragments, reference_boundaries)
    handoff = integration()
    comparison = {
        'production_median_seconds': production['median_seconds'],
        'reference_median_seconds': reference['median_seconds'],
        'production_median_not_higher': production['median_seconds'] <= reference['median_seconds'],
        'production_peak_bytes': production['traced_peak_bytes'],
        'reference_peak_bytes': reference['traced_peak_bytes'],
        'production_peak_not_higher': production['traced_peak_bytes'] <= reference['traced_peak_bytes'],
        'same_learning_outputs': production['theta'] == reference['theta'],
        'extra_transitions_bounded': (production['extra_retained_transitions']
                                      <= production['transitions']),
        'handoff_semantics_equal': all(handoff[key] for key in
                                       ('identities_equal', 'rows_equal',
                                        'theta_equal', 'momentum_equal')),
    }
    print(json.dumps({
        'environment': platform.platform(),
        'python': platform.python_version(),
        'protocol': ('seed 23, 32 actors x 16 fragments x at most 8 steps; '
                     'inputs prebuilt; warm once; five timed updates; separate '
                     'tracemalloc run; outputs retained; spawn, interpreter and '
                     'input generation excluded from timing and peak'),
        'production': production,
        'reference': reference,
        'handoff': handoff,
        'comparison': comparison,
    }, indent=2))


if __name__ == '__main__':
    main()
