#!/usr/bin/env python3
"""
autograder.py  --  CSCI 6660 Bonus Project 1: Bayes Net Inference and Sampling

    python3 autograder.py                 run every question
    python3 autograder.py -q q5           run one question
    python3 autograder.py -q q5 -v        also show the details of passing tests

Every question runs several tests.  A question scores full marks when every
test passes; otherwise it earns its share of the passed tests, rounded down
to the nearest half point.  The tests that grade your submission are the
same kinds of tests, run on more (and different) random Bayes nets.

The expected answers are computed here by brute force: summing the full
joint distribution of each small network.  That is correct but hopelessly
slow on big networks, which is why you are writing the real algorithms.
"""
import argparse
import importlib
import itertools
import json
import math
import os
import random
import signal
import sys
import time
import traceback
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayesnet                                    # noqa: E402
import networks                                    # noqa: E402
from bayesnet import Factor, restrict              # noqa: E402

POINTS = {'q1': 3, 'q2': 3, 'q3': 2, 'q4': 3, 'q5': 4, 'q6': 3, 'q7': 3, 'q8': 4}
TITLES = {'q1': 'Joining factors', 'q2': 'Eliminating a variable', 'q3': 'Normalizing',
          'q4': 'Inference by enumeration', 'q5': 'Variable elimination',
          'q6': 'Prior and rejection sampling', 'q7': 'Likelihood weighting',
          'q8': 'Gibbs sampling'}
EXACT_TOL = 1e-6
TEST_TIMEOUT = 60          # seconds per test


class TestFailure(Exception):
    pass


# ---------------------------------------------------------------- helpers
def stable_seed(*parts):
    return zlib.crc32(repr(parts).encode())


def brute_joint(bn):
    """dict: tuple of values (in bn.variables order) -> probability."""
    out = {}
    for values in itertools.product(*(bn.domains[v] for v in bn.variables)):
        a = dict(zip(bn.variables, values))
        out[values] = bn.joint_probability(a)
    return out


def brute_query(bn, query_vars, evidence):
    """P(query | evidence) as a dict tuple(query values) -> prob."""
    table = {}
    for values, p in brute_joint(bn).items():
        a = dict(zip(bn.variables, values))
        if any(a[e] != x for e, x in evidence.items()):
            continue
        key = tuple(a[q] for q in query_vars)
        table[key] = table.get(key, 0.0) + p
    total = sum(table.values())
    return {k: v / total for k, v in table.items()}


def check_factor(result, variables, expected, tol, label):
    """`expected` maps tuples of values (in `variables` order) to numbers."""
    if not isinstance(result, Factor):
        raise TestFailure('%s: expected a Factor, got %r' % (label, type(result).__name__))
    if set(result.variables) != set(variables):
        raise TestFailure('%s: factor is over %r, expected variables %r'
                          % (label, result.variables, tuple(variables)))
    worst, worst_at = 0.0, None
    for key, want in expected.items():
        a = dict(zip(variables, key))
        got = result.get(a)
        if not isinstance(got, (int, float)) or math.isnan(got):
            raise TestFailure('%s: entry %r is %r' % (label, a, got))
        err = abs(got - want)
        if err > worst:
            worst, worst_at = err, (a, got, want)
    if worst > tol:
        a, got, want = worst_at
        raise TestFailure('%s: entry %s is %.6f, expected %.6f (tolerance %.g)'
                          % (label, fmt(a), got, want, tol))
    return worst


def fmt(a):
    return ', '.join('%s=%s' % kv for kv in a.items()) or '(empty)'


def fmt_query(q, e):
    return 'P(%s%s)' % (', '.join(q), (' | ' + fmt(e)) if e else '')


def factor_table(f):
    return {tuple(a[v] for v in f.variables): f.get(a) for a in f.assignments()}


def all_nets(seed):
    nets = [networks.traffic(), networks.alarm(), networks.sprinkler()]
    for i in range(4):
        nets.append(networks.random_net(seed * 100 + i, n_vars=6, max_parents=2, max_domain=3))
    return nets


def random_queries(bn, rng, k, max_query=2, max_evidence=2, min_evidence_prob=0.0):
    """k random (query, evidence) pairs; evidence values sampled from the net."""
    out, tries = [], 0
    while len(out) < k and tries < 500:
        tries += 1
        vs = list(bn.variables)
        rng.shuffle(vs)
        nq = rng.randint(1, max_query)
        ne = rng.randint(0, max_evidence)
        q, ev_vars = vs[:nq], vs[nq:nq + ne]
        a = {v: rng.choice(bn.domains[v]) for v in bn.variables}
        e = {v: a[v] for v in ev_vars}
        if min_evidence_prob and e:
            pe = sum(p for vals, p in brute_joint(bn).items()
                     if all(dict(zip(bn.variables, vals))[x] == y for x, y in e.items()))
            if pe < min_evidence_prob:
                continue
        out.append((q, e))
    return out


def ve_scope_bound(bn, query_vars, evidence, order):
    """Largest factor VE builds with this order (simulated on scopes only)."""
    scopes = [frozenset(x for x in (bn.parents[v] + (v,)) if x not in evidence) for v in bn.variables]
    size = lambda s: math.prod(len(bn.domains[x]) for x in s)
    biggest = max(size(s) for s in scopes)
    for h in order:
        touching = [s for s in scopes if h in s]
        scopes = [s for s in scopes if h not in s]
        joined = frozenset().union(*touching)
        biggest = max(biggest, size(joined))
        scopes.append(joined - {h})
    final = frozenset().union(*scopes)
    return max(biggest, size(final))


# ---------------------------------------------------------------- tests
def tests_q1(mod, seed):
    tests = []
    for bn in all_nets(seed):
        rng = random.Random(stable_seed(seed, bn.name, 'q1'))
        for k in (1, 2, 3):
            def t(bn=bn, rng_seed=rng.randint(0, 10**9), k=k):
                r = random.Random(rng_seed)
                vs = r.sample(bn.variables, min(k, len(bn.variables)))
                evidence = {}
                if k == 3:
                    ev = r.choice(bn.variables)
                    evidence = {ev: r.choice(bn.domains[ev])}
                fs = [restrict(bn.cpt(v), evidence) for v in vs]
                variables = []
                for f in fs:
                    variables += [x for x in f.variables if x not in variables]
                expected = {}
                for vals in itertools.product(*(bn.domains[x] for x in variables)):
                    a = dict(zip(variables, vals))
                    expected[vals] = math.prod(f.get(a) for f in fs)
                snapshot = [factor_table(f) for f in fs]
                res = mod.join_factors(fs)
                check_factor(res, variables, expected, EXACT_TOL, 'join of ' + ', '.join(repr(f) for f in fs))
                if [factor_table(f) for f in fs] != snapshot:
                    raise TestFailure('join_factors changed one of its input factors')
                return '%s: join of %d factor(s) -> %r' % (bn.name, len(fs), res)
            tests.append(t)

    def t_empty():
        res = mod.join_factors([])
        check_factor(res, [], {(): 1.0}, EXACT_TOL, 'join of an empty list')
        return 'join of [] is the constant factor 1'
    tests.append(t_empty)
    return tests


def tests_q2(mod, seed):
    tests = []
    for bn in all_nets(seed):
        r = random.Random(stable_seed(seed, bn.name, 'q2'))
        for _ in range(3):
            def t(bn=bn, s=r.randint(0, 10**9)):
                rr = random.Random(s)
                v = rr.choice(bn.variables)
                fs = [bn.cpt(v)] + [bn.cpt(c) for c in bn.children[v]]
                variables = []
                for f in fs:
                    variables += [x for x in f.variables if x not in variables]
                big = Factor(variables, bn.domains)
                for a in big.assignments():
                    big.set(a, math.prod(f.get(a) for f in fs))
                target = rr.choice(variables)
                keep = [x for x in variables if x != target]
                expected = {}
                for a in big.assignments():
                    key = tuple(a[x] for x in keep)
                    expected[key] = expected.get(key, 0.0) + big.get(a)
                snap = factor_table(big)
                res = mod.eliminate(big, target)
                check_factor(res, keep, expected, EXACT_TOL, 'eliminate %s from %r' % (target, big))
                if factor_table(big) != snap:
                    raise TestFailure('eliminate changed its input factor')
                return '%s: sum %s out of %r' % (bn.name, target, big)
            tests.append(t)

    def t_bad():
        f = networks.traffic().cpt('T')
        try:
            mod.eliminate(f, 'L')
        except ValueError:
            return 'eliminating a variable the factor lacks raises ValueError'
        raise TestFailure('eliminate(P(T|R), "L") should raise ValueError')
    tests.append(t_bad)
    return tests


def tests_q3(mod, seed):
    tests = []
    for bn in all_nets(seed):
        def t(bn=bn):
            v = bn.variables[-1]
            f = Factor(bn.cpt(v).variables, bn.domains)
            r = random.Random(stable_seed(seed, bn.name, 'q3'))
            for a in f.assignments():
                f.set(a, r.uniform(0, 5))
            tot = f.total()
            expected = {k: x / tot for k, x in factor_table(f).items()}
            snap = factor_table(f)
            res = mod.normalize(f)
            check_factor(res, f.variables, expected, EXACT_TOL, 'normalize %r' % f)
            if factor_table(f) != snap:
                raise TestFailure('normalize changed its input factor')
            return '%s: normalize a random factor over %r' % (bn.name, f.variables)
        tests.append(t)

    def t_zero():
        f = Factor(('R',), {'R': ['+r', '-r']}, {('+r',): 0, ('-r',): 0})
        try:
            mod.normalize(f)
        except ValueError:
            return 'normalizing an all-zero factor raises ValueError'
        except ZeroDivisionError:
            raise TestFailure('normalize of an all-zero factor raised ZeroDivisionError, expected ValueError')
        raise TestFailure('normalize of an all-zero factor should raise ValueError')
    tests.append(t_zero)
    return tests


def exact_query_tests(fn_name, mod, seed, ve=False):
    tests = []
    fixed = [
        (networks.traffic(), ['L'], {}),
        (networks.traffic(), ['R'], {'L': '+l'}),
        (networks.alarm(), ['B'], {'J': '+j', 'M': '+m'}),
        (networks.alarm(), ['B', 'E'], {'J': '+j'}),
        (networks.sprinkler(), ['S'], {'W': '+w'}),
    ]
    cases = list(fixed)
    for bn in all_nets(seed)[3:]:
        r = random.Random(stable_seed(seed, bn.name, fn_name))
        for q, e in random_queries(bn, r, 3):
            cases.append((bn, q, e))
    for bn, q, e in cases:
        def t(bn=bn, q=q, e=e):
            expected = brute_query(bn, q, e)
            if ve:
                order = [v for v in bn.variables if v not in q and v not in e]
                random.Random(stable_seed(seed, bn.name, tuple(q))).shuffle(order)
                bound = ve_scope_bound(bn, q, e, order)
                Factor.largest_factor_size = 0
                res = getattr(mod, fn_name)(bn, list(q), dict(e), list(order))
                check_factor(res, q, expected, EXACT_TOL, '%s %s' % (bn.name, fmt_query(q, e)))
                if Factor.largest_factor_size > bound:
                    raise TestFailure('%s %s with order %s: built a factor with %d entries; VE with '
                                      'that order never needs more than %d'
                                      % (bn.name, fmt_query(q, e), order, Factor.largest_factor_size, bound))
            else:
                res = getattr(mod, fn_name)(bn, list(q), dict(e))
                check_factor(res, q, expected, EXACT_TOL, '%s %s' % (bn.name, fmt_query(q, e)))
            return '%s %s correct' % (bn.name, fmt_query(q, e))
        tests.append(t)
    return tests


def tests_q4(mod, seed):
    return exact_query_tests('inference_by_enumeration', mod, seed)


def chain_answer(bn, first_value, last):
    # forward pass along the chain: exact P(last | X01 = first_value)
    names = bn.variables
    dist = {first_value: 1.0}
    for prev, cur in zip(names, names[1:]):
        nd = {}
        for pv, pp in dist.items():
            for cv in bn.domains[cur]:
                nd[cv] = nd.get(cv, 0.0) + pp * bn.prob(cur, cv, {prev: pv})
        dist = nd
    return {(k,): v for k, v in dist.items()}


def tests_q5(mod, seed):
    tests = exact_query_tests('variable_elimination', mod, seed, ve=True)

    for n in (25, 60):
        def t_chain(n=n):
            bn = networks.chain(n, seed=seed)
            first, last = bn.variables[0], bn.variables[-1]
            expected = chain_answer(bn, '+', last)
            Factor.largest_factor_size = 0
            Factor.size_limit = 4096
            start = time.time()
            try:
                res = mod.variable_elimination(bn, [last], {first: '+'})
            except MemoryError as e:
                raise TestFailure('chain%d with order=None: %s. Variable elimination never needs a '
                                  'factor with more than 4 entries here' % (n, e))
            finally:
                Factor.size_limit = None
            took = time.time() - start
            check_factor(res, [last], expected, 1e-6, 'chain%d P(%s | %s=+)' % (n, last, first))
            if Factor.largest_factor_size > 16:
                raise TestFailure('chain%d with order=None: largest factor had %d entries; a good '
                                  'order never needs more than 4' % (n, Factor.largest_factor_size))
            return 'chain of %d variables, order=None: correct in %.2fs, largest factor %d entries' % (
                n, took, Factor.largest_factor_size)
        tests.append(t_chain)

    def t_alarm_none():
        bn = networks.alarm()
        Factor.largest_factor_size = 0
        res = mod.variable_elimination(bn, ['B'], {'J': '+j', 'M': '+m'})
        check_factor(res, ['B'], brute_query(bn, ['B'], {'J': '+j', 'M': '+m'}), EXACT_TOL,
                     'alarm P(B | +j, +m), order=None')
        if Factor.largest_factor_size > 8:
            raise TestFailure('alarm P(B | +j,+m) with order=None built a %d-entry factor; '
                              'a good order needs at most 8' % Factor.largest_factor_size)
        return 'alarm P(B | +j, +m) with order=None'
    tests.append(t_alarm_none)
    return tests


def sample_tolerance(n_eff):
    return max(0.015, 5 * math.sqrt(0.25 / max(n_eff, 1)))


def stochastic_query_tests(fn_name, mod, seed, n, min_evidence_prob):
    tests = []
    fixed = [
        (networks.sprinkler(), ['C'], {'W': '+w'}),
        (networks.sprinkler(), ['S', 'R'], {'W': '+w'}),
        (networks.traffic(), ['R'], {'L': '+l'}),
    ]
    cases = list(fixed)
    for bn in all_nets(seed)[3:5]:
        r = random.Random(stable_seed(seed, bn.name, fn_name))
        for q, e in random_queries(bn, r, 2, max_query=1, min_evidence_prob=min_evidence_prob):
            cases.append((bn, q, e))
    for i, (bn, q, e) in enumerate(cases):
        def t(bn=bn, q=q, e=e, i=i):
            expected = brute_query(bn, q, e)
            pe = sum(p for vals, p in brute_joint(bn).items()
                     if all(dict(zip(bn.variables, vals))[x] == y for x, y in e.items()))
            if fn_name == 'gibbs_sampling':
                tol = 0.05          # successive Gibbs states are correlated
            else:
                n_eff = n * pe if fn_name == 'rejection_sampling' else n * 0.5
                tol = sample_tolerance(n_eff)
            rng = random.Random(seed * 7919 + i)
            res = getattr(mod, fn_name)(bn, list(q), dict(e), n, rng)
            worst = check_factor(res, q, expected, tol, '%s %s with %d samples' % (bn.name, fmt_query(q, e), n))
            return '%s %s within %.3f (tolerance %.3f)' % (bn.name, fmt_query(q, e), worst, tol)
        tests.append(t)
    return tests


def tests_q6(mod, seed):
    tests = []

    def t_prior(bn, n=20000):
        rng = random.Random(seed)
        counts = {}
        for _ in range(n):
            s = mod.prior_sample(bn, rng)
            if not isinstance(s, dict) or set(s) != set(bn.variables):
                raise TestFailure('prior_sample must return a dict with a value for every variable; got %r' % (s,))
            for v, x in s.items():
                if x not in bn.domains[v]:
                    raise TestFailure('prior_sample gave %s the value %r, which is not in its domain' % (v, x))
            key = tuple(s[v] for v in bn.variables)
            counts[key] = counts.get(key, 0) + 1
        worst = 0.0
        for key, p in brute_joint(bn).items():
            err = abs(counts.get(key, 0) / n - p)
            if err > worst:
                worst, at = err, (key, counts.get(key, 0) / n, p)
        tol = sample_tolerance(n)
        if worst > tol:
            key, got, want = at
            raise TestFailure('%s: full assignment %s appeared with frequency %.4f, but its joint '
                              'probability is %.4f' % (bn.name, key, got, want))
        return '%s: %d prior samples match the joint within %.4f' % (bn.name, n, worst)

    for bn in [networks.sprinkler(), networks.alarm(), all_nets(seed)[3]]:
        tests.append(lambda bn=bn: t_prior(bn))
    tests += stochastic_query_tests('rejection_sampling', mod, seed, 40000, 0.15)
    return tests


def tests_q7(mod, seed):
    tests = []
    for bn in [networks.sprinkler(), networks.alarm()] + all_nets(seed)[3:5]:
        def t(bn=bn):
            rng = random.Random(seed + 11)
            ev = {bn.variables[-1]: bn.domains[bn.variables[-1]][0]}
            if len(bn.variables) > 3:
                ev[bn.variables[1]] = bn.domains[bn.variables[1]][-1]
            for _ in range(200):
                res = mod.weighted_sample(bn, dict(ev), rng)
                if not (isinstance(res, tuple) and len(res) == 2):
                    raise TestFailure('weighted_sample must return a (sample, weight) pair')
                s, w = res
                if set(s) != set(bn.variables):
                    raise TestFailure('weighted sample must assign every variable; got %r' % (s,))
                for x, y in ev.items():
                    if s[x] != y:
                        raise TestFailure('evidence %s=%s was changed to %s in the sample' % (x, y, s[x]))
                want = math.prod(bn.prob(x, y, s) for x, y in ev.items())
                if abs(w - want) > 1e-9:
                    raise TestFailure('%s: sample %s with evidence %s has weight %.6g, expected '
                                      'P(evidence | parents) = %.6g' % (bn.name, fmt(s), fmt(ev), w, want))
            return '%s: 200 weighted samples keep the evidence and carry the right weight' % bn.name
        tests.append(t)
    tests += stochastic_query_tests('likelihood_weighting', mod, seed, 30000, 0.0)
    return tests


def tests_q8(mod, seed):
    tests = []
    for bn in [networks.sprinkler(), networks.alarm()] + all_nets(seed)[3:7]:
        def t(bn=bn):
            r = random.Random(stable_seed(seed, bn.name, 'q8'))
            joint = brute_joint(bn)
            for _ in range(10):
                var = r.choice(bn.variables)
                a = {v: r.choice(bn.domains[v]) for v in bn.variables}
                scores = {}
                for x in bn.domains[var]:
                    b = dict(a); b[var] = x
                    scores[x] = joint[tuple(b[v] for v in bn.variables)]
                tot = sum(scores.values())
                res = mod.gibbs_conditional(bn, var, dict(a))
                if not isinstance(res, dict):
                    raise TestFailure('gibbs_conditional must return a dict value -> probability')
                for x in bn.domains[var]:
                    if abs(res.get(x, 0.0) - scores[x] / tot) > EXACT_TOL:
                        others = {k: v for k, v in a.items() if k != var}
                        raise TestFailure('%s: P(%s=%s | %s) is %.6f, you returned %r'
                                          % (bn.name, var, x, fmt(others), scores[x] / tot, res.get(x)))
            return '%s: 10 Gibbs conditionals correct' % bn.name
        tests.append(t)
    tests += stochastic_query_tests('gibbs_sampling', mod, seed, 30000, 0.0)
    return tests


TESTS = {'q1': tests_q1, 'q2': tests_q2, 'q3': tests_q3, 'q4': tests_q4,
         'q5': tests_q5, 'q6': tests_q6, 'q7': tests_q7, 'q8': tests_q8}


# ---------------------------------------------------------------- runner
class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_test(t):
    use_alarm = hasattr(signal, 'SIGALRM')
    if use_alarm:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(TEST_TIMEOUT)
    try:
        return True, t()
    except TestFailure as e:
        return False, str(e)
    except _Timeout:
        return False, 'timed out after %d seconds' % TEST_TIMEOUT
    except NotImplementedError as e:
        return False, 'not implemented: %s' % e
    except Exception:
        tb = traceback.format_exc().strip().splitlines()
        return False, 'crashed: ' + ' | '.join(tb[-3:])
    finally:
        if use_alarm:
            signal.alarm(0)


def grade(questions, module_name='inference', seed=1, verbose=False):
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        print('Could not import %s.py:' % module_name)
        traceback.print_exc()
        return {q: {'score': 0, 'max': POINTS[q], 'passed': 0, 'total': 0,
                    'messages': ['import failed']} for q in questions}
    results = {}
    for q in questions:
        print('\nQuestion %s: %s (%d points)' % (q, TITLES[q], POINTS[q]))
        print('=' * 60)
        tests = TESTS[q](mod, seed)
        passed, messages = 0, []
        for i, t in enumerate(tests, 1):
            ok, msg = run_test(t)
            passed += ok
            messages.append(('PASS ' if ok else 'FAIL ') + str(msg))
            if not ok or verbose:
                print('*** %s test %d: %s' % ('PASS' if ok else 'FAIL', i, msg))
        if passed == len(tests):
            score = POINTS[q]
        else:
            score = math.floor(2 * POINTS[q] * passed / len(tests)) / 2
        print('### %s: %d/%d tests passed, %g/%d points' % (q, passed, len(tests), score, POINTS[q]))
        results[q] = {'score': score, 'max': POINTS[q], 'passed': passed,
                      'total': len(tests), 'messages': messages}
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-q', '--question', action='append', choices=sorted(POINTS),
                    help='run only this question (repeatable)')
    ap.add_argument('-v', '--verbose', action='store_true', help='show passing tests too')
    ap.add_argument('--seed', type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument('--module', default='inference', help=argparse.SUPPRESS)
    ap.add_argument('--json', help=argparse.SUPPRESS)
    args = ap.parse_args()
    questions = args.question or sorted(POINTS)
    results = grade(questions, args.module, args.seed, args.verbose)
    total = sum(r['score'] for r in results.values())
    possible = sum(POINTS[q] for q in questions)
    print('\nProvisional grades\n==================')
    for q in questions:
        print('Question %s: %g/%d' % (q, results[q]['score'], POINTS[q]))
    print('------------------\nTotal: %g/%d' % (total, possible))
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(results, fh, indent=1)


if __name__ == '__main__':
    main()
