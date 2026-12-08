"""Final form of the two catalogue rules.

For P <= P_SPLIT (1000 d):  dBIC >= a  and  dBIC + gap >= b
For P >  P_SPLIT:           dBIC_h3 >= a
and, at any period, when the runner-up is a distinct period:  gap >= GAP_FLOOR (5)

  dBIC    = scan_angle_delta_bic (best of harmonic sets 3, 3-5, 3-7, 3-9, minus the orbit)
  dBIC_h3 = scan_angle_delta_bic_h3 (harmonic 3 only)
  gap     = chi2 of the best solution at a period more than 5% away (the runner-up), minus chi2 of the adopted solution
  distinct runner-up = more than 3 sigma_P from the adopted period and, above 1000 d, at less than half the adopted period
                       (above 1000 d a runner-up at a similar or longer period is the same open-ended minimum)
Rule A: a, b = 10, 90.  Rule B: a, b = 30, 90.
(Rule A had b = 70 with the jitter version of the scan test; b = 90 without jitter gives the same decisions, see jitter_test/README.md.)

Period-uniqueness class (period_class): 0 unique (gap >= 10); 1 runner-up within 3 sigma_P; 2 P > 1000 d with the runner-up at a
similar or longer period beyond 3 sigma_P (period open toward long values); 3 distinct alternative period.

For P > P_SPLIT, long_period.py samples the posterior of every solution that passes and sets long_period_flag where the sampled
a0/sigma is below 3. That is a flag; it does not change passes().
"""
import numpy as np
P_SPLIT = 1000.0
GAP_FLOOR = 5.0
RULES = {'A': (10.0, 90.0), 'B': (30.0, 90.0)}
def distinct(P, runner_up_period, sigma_period):
    far = np.abs(runner_up_period - P) >= 3 * sigma_period
    return np.where(P > P_SPLIT, far & (runner_up_period < 0.5 * P), far)
def passes(rule, P, dbic, dbic_h3, gap, runner_up_period=None, sigma_period=None, floor=GAP_FLOOR):
    """Without runner_up_period and sigma_period the gap floor is not applied (the form used before the floor was added)."""
    a, b = RULES[rule]
    k = np.where(P > P_SPLIT, dbic_h3 >= a, (dbic >= a) & (dbic + gap >= b))
    if runner_up_period is not None: k = k & ((gap >= floor) | ~distinct(P, runner_up_period, sigma_period))
    return k
def period_class(P, gap, runner_up_period, sigma_period):
    far = np.abs(runner_up_period - P) >= 3 * sigma_period
    return np.where(gap >= 10, 0, np.where(~far, 1, np.where((P > P_SPLIT) & (runner_up_period >= 0.5 * P), 2, 3))).astype(np.int8)
