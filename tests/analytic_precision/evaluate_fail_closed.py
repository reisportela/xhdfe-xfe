"""Numerical gates plus the required error/no-estimates rejection contract."""
import re

from evaluate import assess as numerical_assessment
from evaluate import selftest as numerical_selftest
import numpy as np


ESTIMATE_FIELDS = frozenset(('beta', 'V', 'parameters', 'covariance_full',
                             'cons', 'residuals', 'recovered_fe'))
STATA_ESTIMATE_ENTRY = re.compile(r'(?:b[1-9][0-9]*|v[1-9][0-9]+)')


def assess(job, result, fixture):
    if result.get('timeout') or result.get('harness_error'):
        return numerical_assessment(job, result, fixture)
    if job.get('expected_rejection') and result.get('rc', 0) == 0 and not result.get('error'):
        return dict(job, result=result, verdict='FAILED_TO_REJECT')
    if job.get('expected_rejection'):
        for name, value in result.items():
            if name not in ESTIMATE_FIELDS and not STATA_ESTIMATE_ENTRY.fullmatch(name):
                continue
            try:
                finite = np.isfinite(np.asarray(value, dtype=float)).any()
            except (TypeError, ValueError, OverflowError):
                return dict(job, result=result, verdict='HARNESS_ERROR', reason=f'Malformed estimate field: {name}')
            if finite:
                return dict(job, result=result, verdict='ERROR_RETAINED_ESTIMATES')
    return numerical_assessment(job, result, fixture)


def selftest(oracle, metadata, frame, fixture):
    numerical_selftest(oracle, metadata, frame, fixture)
    job = dict(engine='xhdfe', expected_rejection=True,
               reject_pattern='deliberate unsupported mode',
               rejection_status=dict(converged=0, iterations=0))
    assert assess(job, dict(rc=0, converged=0, iterations=0), fixture)['verdict'] == 'FAILED_TO_REJECT'
    failed = dict(rc=198, error='deliberate unsupported mode')
    assert assess(job, failed, fixture)['verdict'] == 'UNSUPPORTED_EXPECTED'
    absent = dict(failed, beta=[], V=[], residuals=[], parameters=[None], covariance_full=[[np.nan]],
                  cons=None, recovered_fe=[np.nan], b1=np.nan, v11=None)
    assert assess(job, absent, fixture)['verdict'] == 'UNSUPPORTED_EXPECTED'
    wrong = dict(absent, error='unrelated missing command')
    result = assess(job, wrong, fixture)
    assert result['verdict'] == 'ESTIMATION_ERROR' and result['result'] is wrong
    estimates = dict(beta=oracle['beta'], V=oracle['V_contract'], residuals=[0.1],
                     parameters=oracle['parameters'], covariance_full=oracle['covariance_full'],
                     cons=0., recovered_fe=[0.], b1=0., v11=0.)
    for key, value in estimates.items():
        stale = dict(absent, **{key: value})
        result = assess(job, stale, fixture)
        assert result['verdict'] == 'ERROR_RETAINED_ESTIMATES' and result['result'] is stale
    assert assess(job, dict(absent, parameters={'invalid': 1}), fixture)['verdict'] == 'HARNESS_ERROR'
    assert assess(job, dict(absent, b1=10**400), fixture)['verdict'] == 'HARNESS_ERROR'
