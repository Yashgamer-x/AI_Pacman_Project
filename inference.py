"""
inference.py  --  CSCI 6660 Bonus Project 1: Bayes Net Inference and Sampling

This is the only file you submit.  Fill in every function marked
"*** YOUR CODE HERE ***".  Read bayesnet.py first: it defines Factor,
restrict, BayesNet and sample_value, which you will use throughout.

Every query function returns a Factor over exactly the query variables
(in any order) whose entries sum to 1, e.g. P(B | +j, +m) is a Factor
over ('B',).

Run the autograder with
    python3 autograder.py            (all questions)
    python3 autograder.py -q q3      (one question)
"""
from typing import Set

from bayesnet import Factor, restrict, sample_value


def raise_not_defined():
    import inspect
    caller = inspect.stack()[1][3]
    raise NotImplementedError('%s is not implemented yet' % caller)


# =====================================================================
# Q1 (3 pts): Joining factors
# =====================================================================
def join_factors(factors):
    """Join (pointwise multiply) a list of factors into one factor.

    The result is over the union of the input factors' variables (in any
    order you like).  Each entry is the product of the matching entries of
    the input factors.

    Example: joining P(R) over ('R',) with P(T | R) over ('R', 'T') gives
    P(R, T) over ('R', 'T').

    Joining a single factor returns an equal copy.  Joining an empty list
    returns a factor over no variables whose one entry is 1.0.
    """
    "*** YOUR CODE HERE ***"
    factors = list(factors)
    variables = []
    domains = {}
    for f in factors:
        for v in f.variables:
            if v not in domains:
                variables.append(v)
                domains[v] = f.domains[v]

    result = Factor(variables, domains)
    for a in result.assignments():
        p = 1.0
        for f in factors:
            p *= f.get(a)
        result.set(a, p)
    return result


# =====================================================================
# Q2 (3 pts): Eliminating (summing out) a variable
# =====================================================================
def eliminate(factor, var):
    """Sum `var` out of `factor`.

    The result is over the factor's other variables.  Each entry is the
    sum over all values of `var`.

    Example: eliminating 'R' from P(R, T) gives P(T).
    Raise a ValueError if `var` is not one of the factor's variables.
    """
    "*** YOUR CODE HERE ***"
    if var not in factor.variables:
        raise ValueError('Cannot eliminate %s: factor is over %r' % (var, factor.variables))

    keep = [v for v in factor.variables if v != var]
    result = Factor(keep, factor.domains)
    for a in result.assignments():
        total = 0.0
        full = dict(a)
        for x in factor.domains[var]:
            full[var] = x
            total += factor.get(full)
        result.set(a, total)
    return result


# =====================================================================
# Q3 (2 pts): Normalizing
# =====================================================================
def normalize(factor):
    """Return a new factor over the same variables whose entries are this
    factor's entries divided by their sum, so they add up to 1.

    Do not modify the input factor.  Raise a ValueError if the entries
    sum to zero.
    """
    "*** YOUR CODE HERE ***"
    total = factor.total()
    if total == 0:
        raise ValueError('Cannot normalize a factor whose entries sum to zero')

    result = Factor(factor.variables, factor.domains)
    for a in factor.assignments():
        result.set(a, factor.get(a) / total)
    return result


# =====================================================================
# Q4 (3 pts): Inference by enumeration
# =====================================================================
def inference_by_enumeration(bn, query_vars, evidence):
    """Compute P(query_vars | evidence) by enumeration.

    bn          a BayesNet
    query_vars  list of query variable names (not in evidence)
    evidence    dict variable -> observed value

    The procedure from lecture:
      1. Start from bn.factors(evidence): every CPT with the evidence selected.
      2. Join ALL of them into one factor.
      3. Sum out every hidden variable (neither query nor evidence).
      4. Normalize.
    Return a Factor over the query variables.
    """
    "*** YOUR CODE HERE ***"
    joint = join_factors(bn.factors(evidence))
    for h in bn.variables:
        if h not in query_vars and h not in evidence:
            joint = eliminate(joint, h)
    return normalize(joint)


# =====================================================================
# Q5 (4 pts): Variable elimination
# =====================================================================
def variable_elimination(bn, query_vars, evidence, order=None):
    """Compute P(query_vars | evidence) by variable elimination.

    Start from bn.factors(evidence).  For each hidden variable H in turn:
    join only the factors that mention H, sum H out of the result, and put
    the new factor back.  When no hidden variables are left, join what
    remains and normalize.

    order  the elimination order for the hidden variables.  If it is None,
           choose an order yourself.  Any sensible rule works; a simple one
           is to pick, each time, the hidden variable whose join would
           produce the smallest factor.

    The autograder checks the answer AND that you never build a factor much
    larger than VE needs, so do not just call inference_by_enumeration.
    Return a Factor over the query variables.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()


# =====================================================================
# Q6 (3 pts): Prior sampling and rejection sampling
# =====================================================================
def prior_sample(bn, rng):
    """Draw one sample from the joint distribution of `bn`.

    Visit the variables in topological order (bn.variables already is) and
    sample each one from P(X | parents), given the values already drawn.
    Use sample_value(distribution, rng) to draw a value; bn.conditional(X,
    assignment) gives the distribution.  Return the full assignment dict.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()


def rejection_sampling(bn, query_vars, evidence, n, rng):
    """Estimate P(query_vars | evidence) from `n` prior samples.

    Draw n samples the prior-sampling way.  Reject (throw away) every
    sample that disagrees with the evidence; you may stop generating a
    sample as soon as an evidence variable gets the wrong value.  Count the
    query values of the samples you keep, and normalize.

    n counts ALL samples generated, including rejected ones.
    Return a Factor over the query variables.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()


# =====================================================================
# Q7 (3 pts): Likelihood weighting
# =====================================================================
def weighted_sample(bn, evidence, rng):
    """Draw one likelihood-weighted sample.

    Start with weight w = 1.0.  Visit the variables in topological order.
    For an evidence variable, set it to its observed value and multiply w
    by P(observed value | parents).  For any other variable, sample it from
    P(X | parents) as in prior sampling.

    Return the pair (sample, w), where sample is the full assignment dict.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()


def likelihood_weighting(bn, query_vars, evidence, n, rng):
    """Estimate P(query_vars | evidence) from `n` weighted samples.

    Add each sample's weight to the entry for its query values, then
    normalize.  Return a Factor over the query variables.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()


# =====================================================================
# Q8 (4 pts): Gibbs sampling
# =====================================================================
def gibbs_conditional(bn, var, assignment):
    """Return P(var | all other variables), as a dict value -> probability
    that sums to 1.

    `assignment` gives a value to every variable (its value for `var` is
    ignored).  As shown in lecture, almost everything cancels: for each
    value x of var, multiply P(var = x | parents(var)) by
    P(c | parents(c)) for every child c of var, then normalize.  Use
    bn.parents, bn.children and bn.prob.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()


def gibbs_sampling(bn, query_vars, evidence, n, rng, burn_in=200):
    """Estimate P(query_vars | evidence) by Gibbs sampling.

    1. Fix the evidence variables to their observed values.
    2. Give every other variable a starting value.  Drawing it with
       weighted_sample(bn, evidence, rng) is a good choice, because that
       state is guaranteed to be consistent with the evidence.
    3. Repeat: pick a non-evidence variable and resample it from
       gibbs_conditional(bn, var, state) using sample_value.
       (Cycling through the non-evidence variables in order is fine.)
    4. After `burn_in` resampling steps, count the query values of the
       state after every step, for `n` more steps.  Normalize the counts.

    Return a Factor over the query variables.
    """
    "*** YOUR CODE HERE ***"
    raise_not_defined()
