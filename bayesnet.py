"""
bayesnet.py  --  CSCI 6660 Bonus Project 1: Bayes Net Inference and Sampling

Provided code. You do NOT need to change this file, but you should read it:
every function you write in inference.py uses the Factor and BayesNet
classes defined here.

Conventions
-----------
* A variable is a string, e.g. 'Rain'.
* A value is a string, e.g. '+r' or '-r'.
* An assignment (or evidence) is a dict mapping variables to values,
  e.g. {'Rain': '+r', 'Traffic': '-t'}.
"""
import itertools
import random


class Factor:
    """A table that maps every assignment of `variables` to a number.

    Factor(variables, domains, table)
        variables : tuple of variable names, in a fixed order
        domains   : dict  variable -> list of values (only for `variables`)
        table     : dict  tuple-of-values -> float, where the i-th value in
                    the tuple belongs to variables[i]. Missing rows count as 0.

    A CPT such as P(T | R) is just a Factor over ('R', 'T').  A factor over
    no variables at all is allowed: its only row is the empty tuple ().

    Useful methods
        f.get(assignment)       value for an assignment dict (extra keys are ignored)
        f.set(assignment, p)    store a value
        f.assignments()         iterate over every full assignment, as dicts
        f.total()               sum of all entries
        f.size()                number of rows, i.e. the product of the domain sizes
    """

    # The autograder reads these to check that variable elimination never
    # builds a factor larger than necessary.  Do not modify them yourself.
    largest_factor_size = 0
    size_limit = None

    def __init__(self, variables, domains, table=None):
        self.variables = tuple(variables)
        if len(set(self.variables)) != len(self.variables):
            raise ValueError('Factor variables must be distinct: %r' % (self.variables,))
        missing = [v for v in self.variables if v not in domains]
        if missing:
            raise ValueError('No domain given for %r' % missing)
        self.domains = {v: list(domains[v]) for v in self.variables}
        if Factor.size_limit is not None and self.size() > Factor.size_limit:
            raise MemoryError('tried to build a factor with %d entries over %d variables'
                              % (self.size(), len(self.variables)))
        self.table = {}
        if table:
            for key, value in table.items():
                self.table[tuple(key)] = float(value)
        Factor.largest_factor_size = max(Factor.largest_factor_size, self.size())

    # ------------------------------------------------------------- access
    def _key(self, assignment):
        try:
            return tuple(assignment[v] for v in self.variables)
        except KeyError as e:
            raise KeyError('Assignment %r is missing variable %s of factor over %r'
                           % (assignment, e, self.variables))

    def get(self, assignment):
        """Value of this factor for `assignment` (a dict; extra keys ignored)."""
        return self.table.get(self._key(assignment), 0.0)

    def set(self, assignment, value):
        self.table[self._key(assignment)] = float(value)

    def assignments(self):
        """Yield every assignment of this factor's variables, as a dict."""
        for values in itertools.product(*(self.domains[v] for v in self.variables)):
            yield dict(zip(self.variables, values))

    def size(self):
        n = 1
        for v in self.variables:
            n *= len(self.domains[v])
        return n

    def total(self):
        return sum(self.get(a) for a in self.assignments())

    # ------------------------------------------------------------- display
    def __repr__(self):
        return 'Factor(%r)' % (self.variables,)

    def __str__(self):
        if not self.variables:
            return 'Factor over no variables: %.6f' % self.get({})
        widths = [max(len(v), max(len(str(x)) for x in self.domains[v])) for v in self.variables]
        head = ' | '.join(v.ljust(w) for v, w in zip(self.variables, widths)) + ' | value'
        lines = [head, '-' * len(head)]
        for a in self.assignments():
            row = ' | '.join(str(a[v]).ljust(w) for v, w in zip(self.variables, widths))
            lines.append('%s | %.6f' % (row, self.get(a)))
        return '\n'.join(lines)


def restrict(factor, evidence):
    """Select the rows of `factor` that agree with `evidence` and drop the
    evidence variables.  For example, restricting P(T | R) to {'R': '+r'}
    gives a factor over ('T',) holding P(T | +r).  Variables in `evidence`
    that the factor does not mention are ignored."""
    keep = [v for v in factor.variables if v not in evidence]
    result = Factor(keep, factor.domains)
    for a in result.assignments():
        full = dict(a)
        full.update({v: evidence[v] for v in factor.variables if v in evidence})
        result.set(a, factor.get(full))
    return result


class BayesNet:
    """A Bayes net: a DAG of variables, each with a CPT P(X | Parents(X)).

        bn.variables          all variables, in TOPOLOGICAL order (parents first)
        bn.domains[X]         list of values of X
        bn.parents[X]         tuple of X's parents
        bn.children[X]        tuple of X's children
        bn.cpt(X)             Factor over parents(X) + (X,), holding P(X | parents)
        bn.prob(X, value, assignment)
                              P(X = value | parents as given in `assignment`)
        bn.conditional(X, assignment)
                              dict value -> P(X = value | parents in `assignment`)
        bn.factors(evidence)  all CPTs, each restricted to `evidence`
                              (the starting point of enumeration and VE)
        bn.joint_probability(assignment)
                              P(full assignment), the product of the CPT entries
    """

    def __init__(self, name, domains, parents, cpts):
        self.name = name
        self.domains = {v: list(d) for v, d in domains.items()}
        self.parents = {v: tuple(parents.get(v, ())) for v in self.domains}
        self._cpts = dict(cpts)
        self.variables = self._topological_order()
        self.children = {v: tuple(c for c in self.variables if v in self.parents[c])
                         for v in self.variables}
        for v in self.variables:
            f = self._cpts[v]
            if f.variables != self.parents[v] + (v,):
                raise ValueError('CPT for %s must be over %r' % (v, self.parents[v] + (v,)))

    def _topological_order(self):
        order, placed = [], set()
        remaining = sorted(self.domains)
        while remaining:
            progress = False
            for v in list(remaining):
                if all(p in placed for p in self.parents[v]):
                    order.append(v)
                    placed.add(v)
                    remaining.remove(v)
                    progress = True
            if not progress:
                raise ValueError('Bayes net %s has a cycle' % self.name)
        return order

    def cpt(self, var):
        return self._cpts[var]

    def prob(self, var, value, assignment):
        a = dict(assignment)
        a[var] = value
        return self._cpts[var].get(a)

    def conditional(self, var, assignment):
        return {x: self.prob(var, x, assignment) for x in self.domains[var]}

    def factors(self, evidence=None):
        evidence = evidence or {}
        return [restrict(self._cpts[v], evidence) for v in self.variables]

    def joint_probability(self, assignment):
        p = 1.0
        for v in self.variables:
            p *= self.prob(v, assignment[v], assignment)
        return p

    def __repr__(self):
        return 'BayesNet(%s: %s)' % (self.name, ', '.join(self.variables))


def sample_value(distribution, rng):
    """Draw one value from `distribution`, a dict value -> probability
    (it does not need to be normalized), using rng.random() exactly once.

    This is the method from lecture: lay the probabilities end to end on
    [0, total) in the dict's order and see where a uniform number falls.
    Example: sample_value({'+r': 0.1, '-r': 0.9}, random.Random(0)) returns '-r'.
    """
    total = sum(distribution.values())
    if total <= 0:
        raise ValueError('Cannot sample from a distribution with total %r' % total)
    u = rng.random() * total
    running = 0.0
    last = None
    for value, p in distribution.items():
        running += p
        last = value
        if u < running:
            return value
    return last


def make_cpt(var, parents, domains, rows):
    """Build P(var | parents) from a compact dict.

    rows maps a tuple of parent values to a list of probabilities, one per
    value of `var`, in domain order.  With no parents use the key ().
    """
    f = Factor(tuple(parents) + (var,), domains)
    for parent_values, probs in rows.items():
        for value, p in zip(domains[var], probs):
            f.table[tuple(parent_values) + (value,)] = float(p)
    return f
