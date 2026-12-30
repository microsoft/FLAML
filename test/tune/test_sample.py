from collections import Counter

import numpy as np

from flaml.tune import choice
from flaml.tune.sample import (
    BaseSampler,
    Domain,
    Integer,
    PolynomialExpansionSet,
    lograndint,
    loguniform,
    qlograndint,
    qloguniform,
    qrandint,
    qrandn,
    quniform,
    randint,
    randn,
    uniform,
)


def test_sampler():
    print(randn().sample(size=2))
    print(PolynomialExpansionSet(), BaseSampler())
    print(qrandn(2, 10, 2).sample(size=2))
    c = choice([1, 2])
    print(c.domain_str, len(c), c.is_valid(3))
    c = choice([1, 2], order=False)
    print(c.domain_str, len(c), c.ordered)
    i = randint(1, 10)
    print(i.domain_str, i.is_valid(10))
    d = Domain()
    print(d.domain_str, d.is_function())
    d.default_sampler_cls = BaseSampler
    print(d.get_sampler())


def _sampled_values(domain, n=5000, seed=0):
    rs = np.random.RandomState(seed)
    return {domain.sample(spec=None, random_state=rs) for _ in range(n)}


def test_qrandint_reaches_inclusive_upper_bound():
    # docstring: "lower is inclusive, upper is also inclusive (!)"
    values = _sampled_values(qrandint(1, 10))
    assert 10 in values
    assert values <= set(range(1, 11))

    # the exact q=1 shape used by flaml.automl.time_series.ts_model's own ARIMA/SARIMAX
    # search spaces (e.g. tune.qrandint(lower=0, upper=6, q=1))
    values = _sampled_values(qrandint(0, 6, q=1))
    assert 6 in values
    assert values <= set(range(0, 7))


def test_qrandint_reaches_inclusive_upper_bound_q_gt_1():
    # 0..10 in steps of 2 is exactly 10 = 5*2, so 10 is a valid grid point and must be
    # reachable. Also verifies test_space.py's own documented -21..12 step-3 example,
    # which the pre-fix rounding happens to satisfy by coincidence for that shape.
    values = _sampled_values(qrandint(0, 10, 2))
    assert 10 in values
    assert all(v % 2 == 0 for v in values)
    assert values <= set(range(0, 11))

    values = _sampled_values(qrandint(-21, 12, 3))
    assert 12 in values
    assert all(v % 3 == 0 for v in values)
    assert values <= set(range(-21, 13))


def test_qlograndint_reaches_inclusive_upper_bound():
    values = _sampled_values(qlograndint(1, 100, q=1))
    assert 100 in values
    assert values <= set(range(1, 101))


def test_randint_stays_exclusive_upper_bound():
    # plain randint is documented "lower is inclusive, upper is exclusive" and must be
    # untouched by the qrandint/qlograndint inclusive-upper fix.
    values = _sampled_values(randint(1, 10))
    assert 10 not in values
    assert values <= set(range(1, 10))


def test_qrandint_returns_plain_int_scalar_and_batched():
    # the q=1 default path used to route through float division, turning an integer
    # domain's samples into np.float64 and losing precision above 2**53. A batched draw
    # historically came back as an integer ndarray (not a Python list of ints), so check
    # the container and dtype, not just each element's Python-level type.
    domain = qrandint(0, 6, q=1)
    scalar = domain.sample(spec=None, random_state=np.random.RandomState(0))
    assert type(scalar) is int

    batched = domain.sample(spec=None, size=5, random_state=np.random.RandomState(0))
    assert isinstance(batched, np.ndarray)
    assert np.issubdtype(batched.dtype, np.integer)

    # q > 1 historically returned a plain Python list, not an ndarray; only the q == 1
    # default path returns the integer ndarray checked above.
    q_domain = qrandint(0, 20, 5)
    batched_q = q_domain.sample(spec=None, size=5, random_state=np.random.RandomState(0))
    assert isinstance(batched_q, list)
    assert all(isinstance(v, (int, np.integer)) for v in batched_q)
    assert all(v % 5 == 0 for v in batched_q)


def test_qrandint_batched_q1_preserves_underlying_sampler_dtype():
    # The batched q == 1 path used to force np.int64 on the sampled indices before
    # returning them. RandomState.randint (the wrapped sampler here) returns the
    # platform's own default int dtype, int32 on Windows and int64 on Linux/macOS, and
    # forcing int64 silently widened it there. q == 1 does not need the multiply-by-q
    # step at all, so the fix returns the sampler's own array untouched.
    from flaml.tune.sample import Integer, Quantized

    class _Int32Sampler:
        def sample(self, domain, spec=None, size=1, random_state=None):
            return (np.arange(size, dtype=np.int32) + int(domain.lower)).astype(np.int32)

    domain = Integer(0, 20)
    domain.set_sampler(Quantized(_Int32Sampler(), 1))
    batched = domain.sample(spec=None, size=5, random_state=np.random.RandomState(0))
    assert isinstance(batched, np.ndarray)
    assert batched.dtype == np.int32


def test_qrandint_large_bound_keeps_integer_precision():
    # values above 2**53 cannot round-trip through float64; a grid point must come back
    # exactly, not off by a rounding error introduced by the sampler.
    lower, upper, q = 0, 2**60, 2**50
    rs = np.random.RandomState(0)
    for _ in range(20):
        v = qrandint(lower, upper, q).sample(spec=None, random_state=rs)
        assert lower <= v <= upper
        assert v % q == 0


def test_qrandint_large_nonzero_lower_bound_batched():
    # a nonzero lower bound above 2**53 used to reach `domain.lower / self.q` as a float
    # division, which can drop precision and land a scalar sample below the requested
    # lower bound, or overflow a narrower int dtype (e.g. int32 on Windows) once the batch
    # path multiplies the sampled index back up by q.
    lower, upper, q = 2**55, 2**55 + 2**50 * 8, 2**50
    rs = np.random.RandomState(0)
    batched = qrandint(lower, upper, q).sample(spec=None, size=50, random_state=rs)
    # q > 1 (as here) returns a plain Python list, not an ndarray; see
    # test_qrandint_returns_plain_int_scalar_and_batched for the q == 1 ndarray contract.
    assert isinstance(batched, list)
    assert all(isinstance(v, (int, np.integer)) for v in batched)
    for v in batched:
        v = int(v)
        assert lower <= v <= upper, v
        assert (v - lower) % q == 0, v


def test_qrandint_batched_beyond_int64_range():
    # the batched q > 1 path used to multiply the grid index by q as a numpy int64
    # operation; once index * q exceeds 2**63 - 1 that multiply silently wraps, so a
    # value can come back negative or otherwise outside the requested domain even
    # though the sampled index itself is small. Python-int multiplication has no such
    # ceiling.
    lower, upper, q = 0, 2**65, 2**62
    assert upper > 2**63 - 1
    rs = np.random.RandomState(0)
    batched = qrandint(lower, upper, q).sample(spec=None, size=50, random_state=rs)
    assert isinstance(batched, list)
    for v in batched:
        v = int(v)
        assert lower <= v <= upper, v
        assert v % q == 0, v


def test_qrandint_grid_bins_are_uniform_including_top_bin():
    # the pre-fix implementation extended the raw draw's range by a full q and clamped
    # the overshoot into the top bin, giving it roughly 1.4x the width of an interior
    # bin. With 5 equal-width bins (0, 5, 10, 15, 20) over 200000 draws, every bin's
    # count should sit close to the uniform expectation of 40000.
    rs = np.random.RandomState(0)
    n = 200000
    counts = Counter(qrandint(0, 20, 5).sample(spec=None, random_state=rs) for _ in range(n))
    assert set(counts) == {0, 5, 10, 15, 20}
    expected = n / 5
    for bin_value, count in counts.items():
        assert abs(count - expected) / expected < 0.05, (bin_value, count, expected)


def test_qlograndint_large_bound_keeps_integer_precision():
    lower, upper, q = 1, 2**60, 2**50
    rs = np.random.RandomState(0)
    for _ in range(20):
        v = qlograndint(lower, upper, q).sample(spec=None, random_state=rs)
        assert lower <= v <= upper
        assert v % q == 0


def test_qlograndint_stays_log_uniform_when_lower_much_greater_than_q():
    # qlograndint(1000, 1010, 1) must sample log-uniformly over the actual grid
    # {1000, 1001, ..., 1010}, not over an index rebased to start at 1: LogUniform is
    # scale-invariant under multiplication (X ~ LogUniform(a, b) => qX ~ LogUniform(qa,
    # qb)) but not under an arbitrary additive shift. The pre-fix rebase-to-1
    # implementation instead sampled log-uniformly over the unrelated index range
    # {1..11}, which for this domain has an expected value around 1003.4 instead of the
    # analytic LogUniform(1000, 1010) mean below; the gap (~1.6) is over 200 standard
    # errors of the mean at this sample size, so this is not a flaky comparison.
    lower, upper, q = 1000, 1010, 1
    rs = np.random.RandomState(0)
    n = 200000
    samples = [qlograndint(lower, upper, q).sample(spec=None, random_state=rs) for _ in range(n)]
    empirical_mean = sum(samples) / n
    analytic_mean = (upper - lower) / np.log(upper / lower)
    assert abs(empirical_mean - analytic_mean) < 0.1, (empirical_mean, analytic_mean)


def test_quantized_custom_integer_sampler_q1_gets_actual_domain():
    # A subclass of Integer._Uniform is not one of the two built-in grid-aware samplers
    # by exact type, so q == 1 must call it directly on the real (lower, upper) domain,
    # exactly as it did before this PR's grid-index rewrite existed.
    class _EchoUniform(Integer._Uniform):
        seen_domains = []

        def sample(self, domain, spec=None, size=1, random_state=None):
            _EchoUniform.seen_domains.append((domain.lower, domain.upper))
            return 12 if size == 1 else np.array([12] * size)

    _EchoUniform.seen_domains.clear()
    domain = Integer(0, 20)
    domain.set_sampler(_EchoUniform())
    domain = domain.quantized(1)

    assert domain.sample(random_state=np.random.RandomState(0)) == 12
    assert _EchoUniform.seen_domains[-1] == (0, 20)

    batch = domain.sample(size=4, random_state=np.random.RandomState(0))
    assert list(batch) == [12, 12, 12, 12]
    assert _EchoUniform.seen_domains[-1] == (0, 20)


def test_quantized_custom_integer_sampler_q_gt_1_gets_actual_domain():
    # For q > 1 a non-built-in sampler must fall through to the historical actual-value
    # quantization (round the sampler's own output to the nearest multiple of q), not
    # the grid-index transform reserved for Integer._Uniform/_LogUniform: the sampler
    # sees real bounds aligned to the grid, never an index domain.
    class _RecordingUniform(Integer._Uniform):
        seen_domains = []

        def sample(self, domain, spec=None, size=1, random_state=None):
            _RecordingUniform.seen_domains.append((domain.lower, domain.upper))
            return domain.lower if size == 1 else np.array([domain.lower] * size)

    _RecordingUniform.seen_domains.clear()
    domain = Integer(0, 20)
    domain.set_sampler(_RecordingUniform())
    domain = domain.quantized(2)

    scalar = domain.sample(random_state=np.random.RandomState(0))
    assert scalar == 0
    assert _RecordingUniform.seen_domains[-1] == (0, 20)

    batch = domain.sample(size=3, random_state=np.random.RandomState(0))
    assert list(batch) == [0, 0, 0]
    assert _RecordingUniform.seen_domains[-1] == (0, 20)


def test_quniform_and_qloguniform_sample_both_bounds():
    # 0.3 / 0.1 == 2.9999999999999996, so flooring it dropped the documented inclusive
    # upper bound 0.3 from quniform(0.1, 0.3, 0.1). 0.07 / 0.01 == 7.000000000000001, so
    # ceiling it would drop the lower bound 0.07.
    for lower, upper, q in [(0.1, 0.3, 0.1), (0.1, 0.7, 0.1), (0.05, 0.35, 0.05), (0.07, 0.1, 0.01)]:
        grid = {round(i * q, 10) for i in range(round(lower / q), round(upper / q) + 1)}
        for domain in (quniform(lower, upper, q), qloguniform(lower, upper, q)):
            samples = domain.sample(size=5000, random_state=np.random.RandomState(0))
            assert {round(float(s), 10) for s in samples} == grid, (domain, lower, upper, q)
            assert all(domain.is_valid(s) for s in samples)


def test_quniform_off_grid_bound_with_large_ratio_stays_on_grid():
    # 1000000000.25 is within the 1e-9 relative tolerance the bound check allows, but it is
    # not a multiple of 0.5, so the sampler must round it up to 1000000000.5, not down.
    for domain in (quniform(1000000000.25, 1000000002.25, 0.5), qloguniform(1000000000.25, 1000000002.25, 0.5)):
        samples = domain.sample(size=2000, random_state=np.random.RandomState(0))
        assert {float(s) for s in samples} == {1000000000.5, 1000000001.0, 1000000001.5, 1000000002.0}, domain
    # At 1e15 a relative tolerance covers a fraction of q, and the log sampler returns values
    # just outside its bounds; every sample must still be an integer inside the domain.
    lower, upper = 1000000000000000.25, 1000000000000002.75
    for domain in (quniform(lower, upper, 1.0), qloguniform(lower, upper, 1.0)):
        samples = domain.sample(size=2000, random_state=np.random.RandomState(0))
        assert all(float(s).is_integer() and lower <= s <= upper for s in samples), domain


def test_quniform_and_qloguniform_keep_bounds_computed_as_multiples_of_q():
    # 3 * 0.3 == 0.8999999999999999 and 0.1 * 3 == 0.30000000000000004 are grid points as the
    # samplers build them (k * q), so each must stay reachable, and equal bounds must not invert.
    for lower, upper, q in [(0.3, 3 * 0.3, 0.3), (0.1 * 3, 0.1 * 7, 0.1), (3 * 0.3, 3 * 0.3, 0.3)]:
        expected = {k * q for k in range(round(lower / q), round(upper / q) + 1)}
        for domain in (quniform(lower, upper, q), qloguniform(lower, upper, q)):
            samples = domain.sample(size=2000, random_state=np.random.RandomState(0))
            assert {float(s) for s in samples} == expected, (domain, lower, upper, q)


def test_quniform_and_qloguniform_accept_integer_bounds_beyond_numpy_int64():
    # 10**20 fits no numpy integer type, so np.isfinite rejects it and np.log gets an object;
    # such bounds sampled fine before exact bound rounding and must keep doing so.
    for domain, lower, upper in ((quniform(0, 10**20, 10), 0, 10**20), (qloguniform(1, 10**20, 1), 1, 10**20)):
        samples = domain.sample(size=200, random_state=np.random.RandomState(0))
        assert all(lower <= s <= upper for s in samples), domain


def test_quniform_and_qloguniform_bounds_need_exact_binary_ratio():
    # 189 * q is just below the upper bound although its written ratio rounds down to 188; a
    # numpy int q must not overflow k * q; integers past 2**53 must not round onto the grid;
    # float32 bounds are on their own grid as printed; 0.9 is a single grid point for q = 0.3.
    q = 0.012436318829314397
    cases = [
        (150 * q, 2.350464258740421, q, {k * q for k in range(150, 190)}),
        (189 * q, 2.350464258740421, q, {189 * q}),
        (2.0, 6.0, np.int64(2), {2.0, 4.0, 6.0}),
        (np.float32(0.3), np.float32(0.5), np.float32(0.1), {float(np.float32(0.3)), 0.4000000059604645, 0.5}),
        (0.9, 0.9, 0.3, {0.9}),
    ]
    for lower, upper, q, expected in cases:
        for domain in (quniform(lower, upper, q), qloguniform(lower, upper, q)):
            samples = domain.sample(size=2000, random_state=np.random.RandomState(0))
            assert all(domain.is_valid(s) for s in samples), (domain, lower, upper, q)
            assert {float(s) for s in samples} == expected, (domain, lower, upper, q)
    samples = quniform(0, 2**53, 2**53 + 1).sample(size=200, random_state=np.random.RandomState(0))
    assert set(samples) == {0}
    upper = float(2**63)
    for domain in (quniform(2.0, upper, np.int64(2)), qloguniform(2.0, upper, np.int64(2))):
        samples = domain.sample(size=200, random_state=np.random.RandomState(0))
        assert all(2.0 <= s <= upper for s in samples), domain


def test_quniform_and_qloguniform_numpy_integer_bounds_match_python_ints():
    # Fraction(np.int64(1)) keeps a numpy numerator, which overflowed against the binary
    # denominator of 0.1: quniform only returned the lower bound and qloguniform raised.
    for int_type in (np.int32, np.int64):
        for sampler in (quniform, qloguniform):
            domain = sampler(int_type(1), int_type(1000), 0.1)
            samples = domain.sample(size=20, random_state=np.random.RandomState(0))
            assert len(set(samples)) > 1, domain
            assert all(1 <= s <= 1000 for s in samples), domain
            assert samples == sampler(1, 1000, 0.1).sample(size=20, random_state=np.random.RandomState(0)), domain


def test_quantized_float32_singleton_and_negative_step_keep_their_domains():
    q = np.float32(0.1)
    b = np.float32(9) * q  # rounded in float32, so not 9 * float64(q)
    for sampler in (quniform, qloguniform):
        samples = sampler(b, b, q).sample(size=3, random_state=np.random.default_rng(0))
        assert len(set(samples)) == 1 and abs(samples[0] - 0.9) < 1e-6
        # The exact ratio is about 999999985.1, far from the index 10**9 that float32 division gives.
        b_large = np.float32(1e8)
        samples = sampler(b_large, b_large, q).sample(size=3, random_state=np.random.default_rng(0))
        assert set(samples) == {1e8}
    # The grid is the same for -q: 2, 4, 6.
    samples = quniform(2, 6, -2).sample(size=50, random_state=np.random.RandomState(0))
    assert set(samples) == {2.0, 4.0, 6.0}
    assert len(qrandn(0, 1, -2).sample(size=3, random_state=np.random.RandomState(0))) == 3
    # abs(np.int8(-128)) overflows to -128, which used to invert the normal sampler's bounds.
    assert len(qrandn(0, 100, np.int8(-128)).sample(size=3, random_state=np.random.RandomState(0))) == 3
    # An integral-valued float bound can be a rounded product: its grid point is 3 * (2**53 - 1) itself.
    b = float(2**53 - 1) * 3.0
    assert set(quniform(b, b, 3.0).sample(size=3, random_state=np.random.default_rng(0))) == {b}


def test_quniform_does_not_admit_a_written_decimal_far_from_its_float_bound():
    # str(1000000000000000.375) is '1000000000000000.4', 0.025 away: that is not on the 0.2 grid.
    samples = quniform(1e15, 1000000000000000.375, 0.2).sample(size=200, random_state=np.random.RandomState(0))
    assert max(samples) <= 1000000000000000.2


def test_quantized_fractional_steps_keep_endpoints_and_float32_indices_stay_exact():
    # 5 * (1 / 7) is one float step below 5 / 7, which used to invert a singleton's bounds.
    for sampler in (quniform, qloguniform):
        for lower, upper, q, count in [
            (5 / 7, 10 / 7, 1 / 7, 6),
            (1 / 11, 5 / 11, 1 / 11, 5),
            (5 / 7, 5 / 7, 1 / 7, 1),
        ]:
            domain = sampler(lower, upper, q)
            samples = domain.sample(size=3000, random_state=np.random.RandomState(0))
            assert len(set(samples)) == count, (domain, lower, upper, q)
            assert all(domain.is_valid(s) for s in samples), (domain, lower, upper, q)
    # float32 cannot hold index 333333333, so it must not admit 1e9, which is not a multiple of 3.
    samples = quniform(np.float32(1e9), np.float32(1000000128), np.float32(3)).sample(
        size=3000, random_state=np.random.RandomState(0)
    )
    assert min(samples) == 1000000002.0


def test_quantized_oversized_index_and_off_grid_bound_next_to_exact_step():
    for sampler in (quniform, qloguniform):
        # The grid index does not fit the bound's dtype, although the bound does.
        for domain in (
            sampler(np.float16(1), np.float16(2), np.float64(2.0**-17)),
            sampler(np.float32(1), np.float32(2), np.float64(1e-40)),
        ):
            samples = domain.sample(size=20, random_state=np.random.default_rng(0))
            assert all(1 <= x <= 2 for x in samples)
        # One float step above 1.0 is off the 0.5 grid, so the first grid point is 1.5.
        samples = sampler(1.0000000000000002, 2.0, 0.5).sample(size=200, random_state=np.random.RandomState(0))
        assert set(samples) == {1.5, 2.0}
