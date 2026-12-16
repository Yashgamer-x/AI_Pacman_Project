"""
networks.py  --  example Bayes nets used in lecture and by the autograder.

    traffic()      R -> T -> L                     (lecture: variable elimination)
    alarm()        B, E -> A -> J, M               (lecture: the alarm network)
    sprinkler()    C -> S, R -> W                  (lecture: sampling)
    chain(n)       X1 -> X2 -> ... -> Xn           (VE is fast, enumeration is not)
    random_net(seed, ...)  a random DAG with random CPTs

Try them out in a Python shell:
    >>> import networks
    >>> bn = networks.alarm()
    >>> print(bn.cpt('A'))
"""
import random
from bayesnet import BayesNet, make_cpt


def _build(name, domains, parents, rows):
    cpts = {v: make_cpt(v, parents.get(v, ()), domains, rows[v]) for v in domains}
    return BayesNet(name, domains, parents, cpts)


def traffic():
    d = {'R': ['+r', '-r'], 'T': ['+t', '-t'], 'L': ['+l', '-l']}
    p = {'T': ('R',), 'L': ('T',)}
    rows = {
        'R': {(): [0.1, 0.9]},
        'T': {('+r',): [0.8, 0.2], ('-r',): [0.1, 0.9]},
        'L': {('+t',): [0.3, 0.7], ('-t',): [0.1, 0.9]},
    }
    return _build('traffic', d, p, rows)


def alarm():
    d = {'B': ['+b', '-b'], 'E': ['+e', '-e'], 'A': ['+a', '-a'],
         'J': ['+j', '-j'], 'M': ['+m', '-m']}
    p = {'A': ('B', 'E'), 'J': ('A',), 'M': ('A',)}
    rows = {
        'B': {(): [0.001, 0.999]},
        'E': {(): [0.002, 0.998]},
        'A': {('+b', '+e'): [0.95, 0.05], ('+b', '-e'): [0.94, 0.06],
              ('-b', '+e'): [0.29, 0.71], ('-b', '-e'): [0.001, 0.999]},
        'J': {('+a',): [0.9, 0.1], ('-a',): [0.05, 0.95]},
        'M': {('+a',): [0.7, 0.3], ('-a',): [0.01, 0.99]},
    }
    return _build('alarm', d, p, rows)


def sprinkler():
    d = {'C': ['+c', '-c'], 'S': ['+s', '-s'], 'R': ['+r', '-r'], 'W': ['+w', '-w']}
    p = {'S': ('C',), 'R': ('C',), 'W': ('S', 'R')}
    rows = {
        'C': {(): [0.5, 0.5]},
        'S': {('+c',): [0.1, 0.9], ('-c',): [0.5, 0.5]},
        'R': {('+c',): [0.8, 0.2], ('-c',): [0.2, 0.8]},
        'W': {('+s', '+r'): [0.99, 0.01], ('+s', '-r'): [0.90, 0.10],
              ('-s', '+r'): [0.90, 0.10], ('-s', '-r'): [0.01, 0.99]},
    }
    return _build('sprinkler', d, p, rows)


def chain(n=25, seed=0):
    """X1 -> X2 -> ... -> Xn, binary, with random CPTs."""
    rng = random.Random(seed)
    names = ['X%02d' % i for i in range(1, n + 1)]
    d = {v: ['+', '-'] for v in names}
    p, rows = {}, {}
    for i, v in enumerate(names):
        if i == 0:
            q = rng.uniform(0.2, 0.8)
            rows[v] = {(): [q, 1 - q]}
        else:
            p[v] = (names[i - 1],)
            rows[v] = {}
            for pv in ['+', '-']:
                q = rng.uniform(0.1, 0.9)
                rows[v][(pv,)] = [q, 1 - q]
    return _build('chain%d' % n, d, p, rows)


def random_net(seed, n_vars=6, max_parents=2, max_domain=3):
    """A random DAG over V0..V{n-1} with random CPTs (domain sizes 2..max_domain)."""
    rng = random.Random(seed)
    names = ['V%d' % i for i in range(n_vars)]
    d = {}
    for v in names:
        k = rng.randint(2, max_domain)
        d[v] = ['%s_%d' % (v.lower(), j) for j in range(k)]
    p, rows = {}, {}
    for i, v in enumerate(names):
        k = rng.randint(0, min(i, max_parents))
        ps = tuple(sorted(rng.sample(names[:i], k)))
        if ps:
            p[v] = ps
        rows[v] = {}
        import itertools
        for pv in itertools.product(*(d[x] for x in ps)):
            w = [rng.uniform(0.05, 1.0) for _ in d[v]]
            s = sum(w)
            rows[v][tuple(pv)] = [x / s for x in w]
    return _build('random%d' % seed, d, p, rows)
