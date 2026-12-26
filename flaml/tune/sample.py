# Copyright 2020 The Ray Authors.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This source file is adapted here because ray does not fully support Windows.

# Copyright (c) Microsoft Corporation.
import logging
from copy import copy
from fractions import Fraction
from math import ceil, floor, isclose, isfinite
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

# Backwards compatibility
try:
    # Added in numpy>=1.17 but we require numpy>=1.16
    np_random_generator = np.random.Generator
    LEGACY_RNG = False
except AttributeError:

    class np_random_generator:
        pass

    LEGACY_RNG = True

logger = logging.getLogger(__name__)

try:
    from ray import __version__ as ray_version

    if ray_version.startswith("1."):
        from ray.tune.sample import _BackwardsCompatibleNumpyRng
    else:
        from ray.tune.search.sample import _BackwardsCompatibleNumpyRng
except ImportError:

    class _BackwardsCompatibleNumpyRng:
        """Thin wrapper to ensure backwards compatibility between
        new and old numpy randomness generators.
        """

        _rng = None

        def __init__(
            self,
            generator_or_seed: Optional[Union["np_random_generator", np.random.RandomState, int]] = None,
        ):
            if generator_or_seed is None or isinstance(generator_or_seed, (np.random.RandomState, np_random_generator)):
                self._rng = generator_or_seed
            elif LEGACY_RNG:
                self._rng = np.random.RandomState(generator_or_seed)
            else:
                self._rng = np.random.default_rng(generator_or_seed)

        @property
        def legacy_rng(self) -> bool:
            return not isinstance(self._rng, np_random_generator)

        @property
        def rng(self):
            # don't set self._rng to np.random to avoid picking issues
            return self._rng if self._rng is not None else np.random

        def __getattr__(self, name: str) -> Any:
            # https://numpy.org/doc/stable/reference/random/new-or-different.html
            if self.legacy_rng:
                if name == "integers":
                    name = "randint"
                elif name == "random":
                    name = "rand"
            return getattr(self.rng, name)


RandomState = Union[None, _BackwardsCompatibleNumpyRng, np_random_generator, np.random.RandomState, int]


class Domain:
    """Base class to specify a type and valid range to sample parameters from.
    This base class is implemented by parameter spaces, like float ranges
    (``Float``), integer ranges (``Integer``), or categorical variables
    (``Categorical``). The ``Domain`` object contains information about
    valid values (e.g. minimum and maximum values), and exposes methods that
    allow specification of specific samplers (e.g. ``uniform()`` or
    ``loguniform()``).
    """

    sampler = None
    default_sampler_cls = None

    def cast(self, value):
        """Cast value to domain type"""
        return value

    def set_sampler(self, sampler, allow_override=False):
        if self.sampler and not allow_override:
            raise ValueError(
                "You can only choose one sampler for parameter "
                "domains. Existing sampler for parameter {}: "
                "{}. Tried to add {}".format(self.__class__.__name__, self.sampler, sampler)
            )
        self.sampler = sampler

    def get_sampler(self):
        sampler = self.sampler
        if not sampler:
            sampler = self.default_sampler_cls()
        return sampler

    def sample(
        self,
        spec: Optional[Union[List[Dict], Dict]] = None,
        size: int = 1,
        random_state: "RandomState" = None,
    ):
        if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
            random_state = _BackwardsCompatibleNumpyRng(random_state)
        sampler = self.get_sampler()
        return sampler.sample(self, spec=spec, size=size, random_state=random_state)

    def is_grid(self):
        return isinstance(self.sampler, Grid)

    def is_function(self):
        return False

    def is_valid(self, value: Any):
        """Returns True if `value` is a valid value in this domain."""
        raise NotImplementedError

    @property
    def domain_str(self):
        return "(unknown)"


class Sampler:
    def sample(
        self,
        domain: Domain,
        spec: Optional[Union[List[Dict], Dict]] = None,
        size: int = 1,
        random_state: "RandomState" = None,
    ):
        raise NotImplementedError


class BaseSampler(Sampler):
    def __str__(self):
        return "Base"


class Uniform(Sampler):
    def __str__(self):
        return "Uniform"


class LogUniform(Sampler):
    def __init__(self, base: float = 10):
        self.base = base
        assert self.base > 0, "Base has to be strictly greater than 0"

    def __str__(self):
        return "LogUniform"


class Normal(Sampler):
    def __init__(self, mean: float = 0.0, sd: float = 0.0):
        self.mean = mean
        self.sd = sd

        assert self.sd > 0, "SD has to be strictly greater than 0"

    def __str__(self):
        return "Normal"


class Grid(Sampler):
    """Dummy sampler used for grid search"""

    def sample(
        self,
        domain: Domain,
        spec: Optional[Union[List[Dict], Dict]] = None,
        size: int = 1,
        random_state: "RandomState" = None,
    ):
        return RuntimeError("Do not call `sample()` on grid.")


class Float(Domain):
    class _Uniform(Uniform):
        def sample(
            self,
            domain: "Float",
            spec: Optional[Union[List[Dict], Dict]] = None,
            size: int = 1,
            random_state: "RandomState" = None,
        ):
            if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
                random_state = _BackwardsCompatibleNumpyRng(random_state)
            assert domain.lower > float("-inf"), "Uniform needs a lower bound"
            assert domain.upper < float("inf"), "Uniform needs a upper bound"
            items = random_state.uniform(domain.lower, domain.upper, size=size)
            return items if len(items) > 1 else domain.cast(items[0])

    class _LogUniform(LogUniform):
        def sample(
            self,
            domain: "Float",
            spec: Optional[Union[List[Dict], Dict]] = None,
            size: int = 1,
            random_state: "RandomState" = None,
        ):
            if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
                random_state = _BackwardsCompatibleNumpyRng(random_state)
            assert domain.lower > 0, "LogUniform needs a lower bound greater than 0"
            assert 0 < domain.upper < float("inf"), "LogUniform needs a upper bound greater than 0"
            logmin = np.log(domain.lower) / np.log(self.base)
            logmax = np.log(domain.upper) / np.log(self.base)

            items = self.base ** (random_state.uniform(logmin, logmax, size=size))
            return items if len(items) > 1 else domain.cast(items[0])

    class _Normal(Normal):
        def sample(
            self,
            domain: "Float",
            spec: Optional[Union[List[Dict], Dict]] = None,
            size: int = 1,
            random_state: "RandomState" = None,
        ):
            if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
                random_state = _BackwardsCompatibleNumpyRng(random_state)
            assert not domain.lower or domain.lower == float(
                "-inf"
            ), "Normal sampling does not allow a lower value bound."
            assert not domain.upper or domain.upper == float(
                "inf"
            ), "Normal sampling does not allow a upper value bound."
            items = random_state.normal(self.mean, self.sd, size=size)
            return items if len(items) > 1 else domain.cast(items[0])

    default_sampler_cls = _Uniform

    def __init__(self, lower: Optional[float], upper: Optional[float]):
        # Need to explicitly check for None
        self.lower = lower if lower is not None else float("-inf")
        self.upper = upper if upper is not None else float("inf")

    def cast(self, value):
        return float(value)

    def uniform(self):
        if not self.lower > float("-inf"):
            raise ValueError("Uniform requires a lower bound. Make sure to set the " "`lower` parameter of `Float()`.")
        if not self.upper < float("inf"):
            raise ValueError("Uniform requires a upper bound. Make sure to set the " "`upper` parameter of `Float()`.")
        new = copy(self)
        new.set_sampler(self._Uniform())
        return new

    def loguniform(self, base: float = 10):
        if not self.lower > 0:
            raise ValueError(
                "LogUniform requires a lower bound greater than 0."
                f"Got: {self.lower}. Did you pass a variable that has "
                "been log-transformed? If so, pass the non-transformed value "
                "instead."
            )
        if not 0 < self.upper < float("inf"):
            raise ValueError(
                "LogUniform requires a upper bound greater than 0. "
                f"Got: {self.lower}. Did you pass a variable that has "
                "been log-transformed? If so, pass the non-transformed value "
                "instead."
            )
        new = copy(self)
        new.set_sampler(self._LogUniform(base))
        return new

    def normal(self, mean=0.0, sd=1.0):
        new = copy(self)
        new.set_sampler(self._Normal(mean, sd))
        return new

    def quantized(self, q: float):
        if self.lower > float("-inf") and not isclose(self.lower / q, round(self.lower / q)):
            raise ValueError(f"Your lower variable bound {self.lower} is not divisible by " f"quantization factor {q}.")
        if self.upper < float("inf") and not isclose(self.upper / q, round(self.upper / q)):
            raise ValueError(f"Your upper variable bound {self.upper} is not divisible by " f"quantization factor {q}.")

        new = copy(self)
        new.set_sampler(Quantized(new.get_sampler(), q), allow_override=True)
        return new

    def is_valid(self, value: float):
        return self.lower <= value <= self.upper

    @property
    def domain_str(self):
        return f"({self.lower}, {self.upper})"


class Integer(Domain):
    class _Uniform(Uniform):
        def sample(
            self,
            domain: "Integer",
            spec: Optional[Union[List[Dict], Dict]] = None,
            size: int = 1,
            random_state: "RandomState" = None,
        ):
            if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
                random_state = _BackwardsCompatibleNumpyRng(random_state)
            items = random_state.integers(domain.lower, domain.upper, size=size)
            return items if len(items) > 1 else domain.cast(items[0])

    class _LogUniform(LogUniform):
        def sample(
            self,
            domain: "Integer",
            spec: Optional[Union[List[Dict], Dict]] = None,
            size: int = 1,
            random_state: "RandomState" = None,
        ):
            if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
                random_state = _BackwardsCompatibleNumpyRng(random_state)
            assert domain.lower > 0, "LogUniform needs a lower bound greater than 0"
            assert 0 < domain.upper < float("inf"), "LogUniform needs a upper bound greater than 0"
            logmin = np.log(domain.lower) / np.log(self.base)
            logmax = np.log(domain.upper) / np.log(self.base)

            items = self.base ** (random_state.uniform(logmin, logmax, size=size))
            items = np.floor(items).astype(int)
            return items if len(items) > 1 else domain.cast(items[0])

    default_sampler_cls = _Uniform

    def __init__(self, lower, upper):
        self.lower = lower
        self.upper = upper

    def cast(self, value):
        return int(value)

    def quantized(self, q: int):
        new = copy(self)
        new.set_sampler(Quantized(new.get_sampler(), q), allow_override=True)
        return new

    def uniform(self):
        new = copy(self)
        new.set_sampler(self._Uniform())
        return new

    def loguniform(self, base: float = 10):
        if not self.lower > 0:
            raise ValueError(
                "LogUniform requires a lower bound greater than 0."
                f"Got: {self.lower}. Did you pass a variable that has "
                "been log-transformed? If so, pass the non-transformed value "
                "instead."
            )
        if not 0 < self.upper < float("inf"):
            raise ValueError(
                "LogUniform requires a upper bound greater than 0. "
                f"Got: {self.lower}. Did you pass a variable that has "
                "been log-transformed? If so, pass the non-transformed value "
                "instead."
            )
        new = copy(self)
        new.set_sampler(self._LogUniform(base))
        return new

    def is_valid(self, value: int):
        return self.lower <= value <= self.upper

    @property
    def domain_str(self):
        return f"({self.lower}, {self.upper})"


class Categorical(Domain):
    class _Uniform(Uniform):
        def sample(
            self,
            domain: "Categorical",
            spec: Optional[Union[List[Dict], Dict]] = None,
            size: int = 1,
            random_state: "RandomState" = None,
        ):
            if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
                random_state = _BackwardsCompatibleNumpyRng(random_state)
            # do not use .choice() directly on domain.categories
            # as that will coerce them to a single dtype
            indices = random_state.choice(np.arange(0, len(domain.categories)), size=size)
            items = [domain.categories[index] for index in indices]
            return items if len(items) > 1 else domain.cast(items[0])

    default_sampler_cls = _Uniform

    def __init__(self, categories: Sequence):
        self.categories = list(categories)

    def uniform(self):
        new = copy(self)
        new.set_sampler(self._Uniform())
        return new

    def grid(self):
        new = copy(self)
        new.set_sampler(Grid())
        return new

    def __len__(self):
        return len(self.categories)

    def __getitem__(self, item):
        return self.categories[item]

    def is_valid(self, value: Any):
        return value in self.categories

    @property
    def domain_str(self):
        return f"{self.categories}"


class Quantized(Sampler):
    def __init__(self, sampler: Sampler, q: Union[float, int]):
        self.sampler = sampler
        self.q = q

        assert self.sampler, "Quantized() expects a sampler instance"

    def get_sampler(self):
        return self.sampler

    def sample(
        self,
        domain: Domain,
        spec: Optional[Union[List[Dict], Dict]] = None,
        size: int = 1,
        random_state: "RandomState" = None,
    ):
        if not isinstance(random_state, _BackwardsCompatibleNumpyRng):
            random_state = _BackwardsCompatibleNumpyRng(random_state)

        uses_integer_grid = isinstance(domain, Integer) and type(self.sampler) in (
            Integer._Uniform,
            Integer._LogUniform,
        )
        if self.q == 1 and isinstance(domain, Integer) and not uses_integer_grid:
            return self.sampler.sample(domain, spec, size, random_state=random_state)

        if uses_integer_grid:
            # domain.upper is documented inclusive here (qrandint/qlograndint), while every
            # wrapped Integer sampler draws exclusive of its own domain.upper (randint's own
            # contract). Sample the grid point's own index (value // q), not an index
            # rebased to start at 1: LogUniform is scale-invariant under multiplication
            # (X ~ LogUniform(a, b) implies qX ~ LogUniform(qa, qb)) but not under an
            # arbitrary additive shift, so rebasing to 1 turned qlograndint's draw into a
            # shifted, differently-shaped distribution whenever lower > q. Every point, top
            # one included, is still reachable through exactly one index. Integer
            # arithmetic throughout (no `/`) avoids the float-division precision loss that
            # bit scalar and batched sampling above 2**53.
            q = int(self.q)
            lower_idx = -(-int(domain.lower) // q)  # ceiling division
            upper_idx = int(domain.upper) // q  # floor division
            index_domain = copy(domain)
            index_domain.lower = lower_idx
            index_domain.upper = upper_idx + 1
            indices = self.sampler.sample(index_domain, spec, size, random_state=random_state)
            if size == 1:
                return domain.cast(int(indices) * q)
            # Historically q == 1 (the common default) returned the wrapped sampler's own
            # integer ndarray unchanged (e.g. int32 on Windows, int64 elsewhere), while
            # q > 1 returned a plain Python list computed via safe int64 arithmetic (the
            # float quantization path below still does, via list(quantized)). Multiplying
            # by q == 1 is a no-op on the values, so forcing int64 here only narrowed or
            # widened the sampler's own dtype for no reason; return indices as-is instead.
            if q == 1:
                return indices
            # Grid points above 2**63 - 1 overflow (and silently wrap) a numpy int64
            # multiply, so each index is multiplied as an arbitrary-precision Python int
            # instead of via np.asarray(..., dtype=np.int64) * q.
            return [int(i) * q for i in indices]

        # The grid is the same for -q, so work with |q| (a negative step was accepted before).
        # An integer q becomes a Python int first: abs(np.int8(-128)) overflows and stays negative.
        step_q = abs(int(self.q) if isinstance(self.q, (int, np.integer)) else self.q)

        def grid_point(index):
            # As samples are built: a float64 index times q (float64, so a numpy int q cannot overflow).
            return np.float64(index) * step_q

        def exact(x):
            # Ints stay exact past 2**53 (as Python ints: a numpy numerator overflows in Fraction
            # arithmetic); floats (float32 too) widen exactly.
            return Fraction(int(x)) if isinstance(x, (int, np.integer)) else Fraction(float(x))

        def bound_index(bound, round_bound, step):
            if not isfinite(bound):
                return bound
            # Exact ratio of the binary values: every index it admits gives a grid point inside the
            # bound, since rounding k * q to float cannot cross a bound that is itself a float.
            exact_bound, exact_q = exact(bound), exact(step_q)
            index = round_bound(exact_bound / exact_q)
            # Only for real integer bounds: an integral-valued float such as float(2**53 - 1) * 3.0 may be
            # a rounded product and needs the grid_point check below.
            if isinstance(bound, (int, np.integer)) and exact_q.denominator == 1:
                return index
            # One more index is the bound itself if k * q rounds onto it (3 * 0.3 == 0.8999999999999999)
            # or if the bound and q as written divide exactly (0.3 / 0.1 == 2.9999999999999996 in floats).
            outer = index + step
            # A float32 bound such as np.float32(9) * np.float32(0.1) is rounded in float32, not float64.
            # The index must survive that dtype, or a neighbouring grid point passes for this one.
            in_dtype = (
                isinstance(bound, np.floating)
                # The index can exceed the dtype's range (float16 bounds, tiny float64 q) although the bound does not.
                and abs(outer) <= float(np.finfo(type(bound)).max)
                and int(type(bound)(outer)) == outer
                and type(bound)(outer) * step_q == bound
            )
            # k * q can also miss a bound such as 5 / 7 by one float step; only count that if the step is tiny next to q
            # and q is itself rounded: with an exact q such as 0.5, a bound one step past 1.0 is really off the grid.
            ulp = np.spacing(abs(float(bound)))
            one_step_off = (
                Fraction(str(step_q)) != exact_q and ulp < step_q / 100 and abs(grid_point(outer) - bound) <= ulp
            )
            # The written decimal only counts if it sits within float rounding of the bound: at 1e15 the
            # string '1000000000000000.4' is 0.025 away from the float 1000000000000000.375.
            written = Fraction(str(bound))
            as_written = abs(written - exact_bound) < exact_q / 100 and written / Fraction(str(step_q)) == outer
            if in_dtype or grid_point(outer) == bound or one_step_off or as_written:
                return outer
            return index

        lower_index = bound_index(domain.lower, ceil, -1)
        upper_index = bound_index(domain.upper, floor, 1)
        low, high = grid_point(lower_index), grid_point(upper_index)
        if lower_index > upper_index:
            # The bounds passed the divisibility tolerance, but no grid point lies between them, e.g. both are
            # np.float32(1e8) with q = np.float32(0.1). Sample the bounds as given; the last clip returns a bound.
            low, high = domain.lower, domain.upper
            lower_index, upper_index = upper_index, lower_index
        quantized_domain = copy(domain)
        quantized_domain.lower = float(low)
        quantized_domain.upper = float(high)
        values = self.sampler.sample(quantized_domain, spec, size, random_state=random_state)
        # Clip the index, since a sampler can return a value just outside its bounds (qloguniform at
        # 1e15), then the value: the top point 3 * 0.1 == 0.30000000000000004 must come back as 0.3.
        indices = np.clip(np.round(np.divide(values, step_q)), float(lower_index), float(upper_index))
        quantized = np.clip(grid_point(indices), domain.lower, domain.upper)

        if not isinstance(quantized, np.ndarray):
            return domain.cast(quantized)
        return list(quantized)


class PolynomialExpansionSet:
    def __init__(
        self,
        init_monomials: set = (),
        highest_poly_order: int = None,
        allow_self_inter: bool = False,
    ):
        self._init_monomials = init_monomials
        self._highest_poly_order = highest_poly_order if highest_poly_order is not None else len(self._init_monomials)
        self._allow_self_inter = allow_self_inter

    @property
    def init_monomials(self):
        return self._init_monomials

    @property
    def highest_poly_order(self):
        return self._highest_poly_order

    @property
    def allow_self_inter(self):
        return self._allow_self_inter

    def __str__(self):
        return "PolynomialExpansionSet"


def uniform(lower: float, upper: float):
    """Sample a float value uniformly between ``lower`` and ``upper``.
    Sampling from ``tune.uniform(1, 10)`` is equivalent to sampling from
    ``np.random.uniform(1, 10))``
    """
    return Float(lower, upper).uniform()


def quniform(lower: float, upper: float, q: float):
    """Sample a quantized float value uniformly between ``lower`` and ``upper``.
    Sampling from ``tune.uniform(1, 10)`` is equivalent to sampling from
    ``np.random.uniform(1, 10))``
    The value will be quantized, i.e. rounded to an integer increment of ``q``.
    Quantization makes the upper bound inclusive.
    """
    return Float(lower, upper).uniform().quantized(q)


def loguniform(lower: float, upper: float, base: float = 10):
    """Sugar for sampling in different orders of magnitude.
    Args:
        lower (float): Lower boundary of the output interval (e.g. 1e-4)
        upper (float): Upper boundary of the output interval (e.g. 1e-2)
        base (int): Base of the log. Defaults to 10.
    """
    return Float(lower, upper).loguniform(base)


def qloguniform(lower: float, upper: float, q: float, base: float = 10):
    """Sugar for sampling in different orders of magnitude.
    The value will be quantized, i.e. rounded to an integer increment of ``q``.
    Quantization makes the upper bound inclusive.
    Args:
        lower (float): Lower boundary of the output interval (e.g. 1e-4)
        upper (float): Upper boundary of the output interval (e.g. 1e-2)
        q (float): Quantization number. The result will be rounded to an
            integer increment of this value.
        base (int): Base of the log. Defaults to 10.
    """
    return Float(lower, upper).loguniform(base).quantized(q)


def choice(categories: Sequence):
    """Sample a categorical value.
    Sampling from ``tune.choice([1, 2])`` is equivalent to sampling from
    ``np.random.choice([1, 2])``
    """
    return Categorical(categories).uniform()


def randint(lower: int, upper: int):
    """Sample an integer value uniformly between ``lower`` and ``upper``.
    ``lower`` is inclusive, ``upper`` is exclusive.
    Sampling from ``tune.randint(10)`` is equivalent to sampling from
    ``np.random.randint(10)``
    """
    return Integer(lower, upper).uniform()


def lograndint(lower: int, upper: int, base: float = 10):
    """Sample an integer value log-uniformly between ``lower`` and ``upper``,
    with ``base`` being the base of logarithm.
    ``lower`` is inclusive, ``upper`` is exclusive.
    """
    return Integer(lower, upper).loguniform(base)


def qrandint(lower: int, upper: int, q: int = 1):
    """Sample an integer value uniformly between ``lower`` and ``upper``.

    ``lower`` is inclusive, ``upper`` is also inclusive (!).

    The value will be quantized, i.e. rounded to an integer increment of ``q``.
    Quantization makes the upper bound inclusive.
    """
    return Integer(lower, upper).uniform().quantized(q)


def qlograndint(lower: int, upper: int, q: int, base: float = 10):
    """Sample an integer value log-uniformly between ``lower`` and ``upper``,
    with ``base`` being the base of logarithm.
    ``lower`` is inclusive, ``upper`` is also inclusive (!).
    The value will be quantized, i.e. rounded to an integer increment of ``q``.
    Quantization makes the upper bound inclusive.
    """
    return Integer(lower, upper).loguniform(base).quantized(q)


def randn(mean: float = 0.0, sd: float = 1.0):
    """Sample a float value normally with ``mean`` and ``sd``.
    Args:
        mean (float): Mean of the normal distribution. Defaults to 0.
        sd (float): SD of the normal distribution. Defaults to 1.
    """
    return Float(None, None).normal(mean, sd)


def qrandn(mean: float, sd: float, q: float):
    """Sample a float value normally with ``mean`` and ``sd``.

    The value will be quantized, i.e. rounded to an integer increment of ``q``.

    Args:
        mean: Mean of the normal distribution.
        sd: SD of the normal distribution.
        q: Quantization number. The result will be rounded to an
            integer increment of this value.

    """
    return Float(None, None).normal(mean, sd).quantized(q)


def polynomial_expansion_set(init_monomials: set, highest_poly_order: int = None, allow_self_inter: bool = False):
    return PolynomialExpansionSet(init_monomials, highest_poly_order, allow_self_inter)
