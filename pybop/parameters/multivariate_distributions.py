import warnings

import numpy as np
import scipy.integrate as integrate
import scipy.stats as stats
from scipy.linalg import sqrtm

from pybop.parameters.distributions import (
    BaseDistribution,
    Distribution,
    Gaussian,
    LogNormal,
    Uniform,
)
from pybop.transformation.base_transformation import Transformation
from pybop.transformation.transformations import (
    ComposedTransformation,
    IdentityTransformation,
    LogTransformation,
    ScaledTransformation,
)


class BaseMultivariateDistribution(Distribution):
    """
    A base class for defining multivariate parameter distributions.

    This class extends ``pybop.Distribution`` with methods that reduce the
    output of a multivariate distribution to its individual dimensions.

    Note that, unlike in ``pybop.Distribution``, distribution attributes
    are stored in a dictionary, as multivariate distributions in SciPy
    do not follow the loc/scale convention.

    Attributes
    ----------
    distribution : scipy.stats.rv_continuous
        The underlying continuous random variable distribution.
    properties : dict
        A dictionary with distribution keyword argument names as string
        keys and their values as float values.
    """

    def support(self) -> np.ndarray:
        """Return the support as a numpy array of dimensions (2, n_parameters)."""
        return self.distribution.support(**self.properties)

    def pdf(self, x):
        """Calculates the probability density function (PDF) of the distribution at x."""
        return self.distribution.pdf(x, **self.properties)

    def logpdf(self, x):
        """Calculates the logarithm of the probability density function of the distribution at x."""
        return self.distribution.logpdf(x, **self.properties)

    icdf = None
    """Multivariate distributions have no invertible CDF."""

    def icdf_marginal(self, q, position: int):
        raise NotImplementedError

    def cdf(self, x):
        return self.distribution.cdf(x, **self.properties)

    def cdf_marginal(self, x, position: int):
        """
        Takes the marginal cumulative distribution function (CDF) at x.

        Parameters
        ----------
        x : numpy.ndarray
            The point(s) at which to evaluate the CDF.
        position : int
            The dimension to which to reduce the CDF to.

        Returns
        -------
        float
            The marginal cumulative distribution function value at x.
        """
        return integrate.quad(self.marginal(position), -np.inf, x)[0]

    def rvs(self, size: int = 1, random_state: int | None = None):
        """Generates random variates from the distribution."""
        return self.distribution.rvs(
            **self.properties, size=size, random_state=random_state
        )

    def cov(self):
        """Get the covariance matrix."""
        return self.properties["cov"]

    def std(self):
        """Get the square root of the covariance matrix."""
        return sqrtm(self.cov())

    def get_transformed_distribution(
        self, transform: Transformation
    ) -> BaseDistribution | None:
        """Get the transformed distribution in the search space."""
        transform = (
            transform
            if isinstance(transform, ComposedTransformation)
            else ComposedTransformation([transform] * self._n_parameters)
        )
        self.check_consistent_transformation(transform)

        if isinstance(transform, IdentityTransformation) or all(
            isinstance(t, IdentityTransformation) for t in transform.transformations
        ):
            return self

        transformed_distribution = self._transform(transform)

        if transformed_distribution is None:
            transform_name = (
                transform.transformations[0].name
                if isinstance(transform, ComposedTransformation)
                else transform.name
            )
            raise TypeError(
                f"The transformation of a {self.name} distribution by a "
                f"{transform_name} is undefined or not yet implemented."
            )
        return transformed_distribution

    def check_consistent_transformation(self, transform: Transformation) -> None:
        """Raise an error if a composed transformation contains incompatible types of transformation."""
        for transformation_category in [ScaledTransformation, LogTransformation]:
            transformation_in_category: list[bool] = [
                isinstance(t, transformation_category)
                for t in transform.transformations
            ]
            if any(transformation_in_category) and not all(transformation_in_category):
                raise TypeError(
                    f"All transformations must be of a similar type. Received {[t.name for t in transform.transformations]}"
                )

    def marginal(self, position: int):
        """Return univariate marginal distribution of parameter with index 'position'."""
        raise NotImplementedError


class MultivariateNonparametric(BaseMultivariateDistribution):
    """
    Represents a "freeform" distribution, i.e., one that is defined from
    a random sampling and a kernel density estimate on that sampling.

    Parameters
    ----------
    samples : numpy.ndarray
        The random variates to base the distribution on.
    """

    def __init__(self, samples: np.ndarray):
        super().__init__(
            distribution=stats.gaussian_kde(samples), n_parameters=samples.shape[0]
        )

    def mean(self):
        # scipy.stats.gaussian_kde does not have the method "mean"
        # compute mean based on dataset
        return np.mean(self.distribution.dataset)

    def std(self):
        # scipy.stats.gaussian_kde does not have the method "std"
        # compute standard deviation based on dataset
        return np.std(self.distribution.dataset, ddof=1)

    def rvs(self, size: int = 1, random_state: int | None = None):
        return self.distribution.resample(size, random_state)

    def marginal(self, position: int):
        return MultivariateNonparametric(self.distribution.marginal(position).dataset)


class JointDistribution(BaseMultivariateDistribution):
    """
    Represents a joint multivariate distribution composed of independent
    univariate distributions.

    Parameters
    ----------
    distributions : BaseDistribution
        One or more univariate distributions to combine into a joint
        multivariate distribution.
    """

    def __init__(self, *distributions: BaseDistribution):
        if all(distribution is None for distribution in distributions):
            super().__init__(distribution=None, n_parameters=0)
            self._distributions_list: list[BaseDistribution] = []
            return

        for distribution in distributions:
            if not isinstance(distribution, BaseDistribution):
                raise ValueError(
                    "All distributions must be instances of BaseDistribution. "
                    f"Received {distribution}"
                )
            if isinstance(distribution, BaseMultivariateDistribution):
                raise ValueError(
                    "All distributions must be univariate instances of BaseDistribution. "
                    f"Received {distribution}"
                )

        super().__init__(distribution=None, n_parameters=len(distributions))
        self._distributions_list: list[BaseDistribution] = list(distributions)

    def _validate_input(self, x: float | np.ndarray) -> np.ndarray:
        """Verify input array and check that its leading dimension matches n_parameters."""
        x = np.atleast_1d(self.verify(x))
        if len(x) != self._n_parameters:
            raise ValueError(
                f"Input x must have length {self._n_parameters}, got {len(x)}"
            )
        return x

    def support(self) -> np.ndarray:
        """Return the support as a numpy array of dimensions (2, n_parameters)."""
        return np.asarray([d.support() for d in self._distributions_list]).T

    def mean(self):
        return np.asarray([d.mean() for d in self._distributions_list]).T

    def std(self):
        return np.asarray([d.std() for d in self._distributions_list])

    def cov(self):
        return np.diag(self.std()) ** 2

    def pdf(self, x: float | np.ndarray) -> float:
        """
        Evaluates the probability density function (PDF) of the joint distribution at x.

        Parameters
        ----------
        x : float | np.ndarray
            The point(s) at which to evaluate the PDF. The length of ``x``
            should match the total number of parameters in the joint distribution.

        Returns
        -------
        float
            The joint probability density of the distribution at ``x``.
        """
        x = self._validate_input(x)
        return np.prod(
            [d.pdf(xi) for d, xi in zip(self._distributions_list, x, strict=False)],
            axis=0,
        )

    def cdf(self, x: float | np.ndarray) -> float:
        """
        Evaluates the cumulative distribution function (CDF) of the joint distribution at x.

        Parameters
        ----------
        x : float | np.ndarray
            The point(s) at which to evaluate the CDF. The length of ``x``
            should match the total number of parameters in the joint distribution.

        Returns
        -------
        float
            The joint cumulative distribution value at ``x``.
        """
        x = self._validate_input(x)
        return np.prod(
            [d.cdf(xi) for d, xi in zip(self._distributions_list, x, strict=False)],
            axis=0,
        )

    def cdf_marginal(self, x, position: int):
        """Return the marginal cumulative distribution function (CDF) at x."""
        return self.marginal(position).cdf(x)

    def icdf_marginal(self, q, position: int):
        """Return the marginal inverse cumulative distribution function (iCDF) at q."""
        return self.marginal(position).icdf(q)

    def rvs(self, size: int = 1, random_state: int | None = None):
        """Sample each distribution individually and then compile."""
        rng = (
            np.random.default_rng(random_state)
            if isinstance(random_state, int | np.integer)
            and not isinstance(random_state, bool)
            else random_state
        )
        all_samples = []
        for distribution in self._distributions_list:
            samples = distribution.rvs(size=size, random_state=rng)
            all_samples.append(samples)
        return np.column_stack(all_samples)

    def logpdf(self, x: float | np.ndarray) -> float:
        """
        Evaluates the log of the joint distribution at a given point.

        Parameters
        ----------
        x : float | np.ndarray
            The point(s) at which to evaluate the distribution. The length of ``x``
            should match the total number of parameters in the joint distribution.

        Returns
        -------
        float
            The joint log-probability density of the distribution at ``x``.
        """
        x = self._validate_input(x)
        return sum(
            d.logpdf(xi) for d, xi in zip(self._distributions_list, x, strict=False)
        )

    def logpdfS1(self, x: float | np.ndarray) -> tuple[float, np.ndarray]:
        """
        Evaluates the first derivative of the log of the joint distribution at a given point.

        Parameters
        ----------
        x : float | np.ndarray
            The point(s) at which to evaluate the first derivative. The length of ``x``
            should match the total number of parameters in the joint distribution.

        Returns
        -------
        Tuple[float, np.ndarray]
            A tuple containing the log-probability density and its first derivative at ``x``.
        """
        x = self._validate_input(x)

        log_probs = []
        derivatives = []

        for distribution, xi in zip(self._distributions_list, x, strict=False):
            p, dp = distribution.logpdfS1(xi)
            log_probs.append(p)
            derivatives.append(dp)

        output = sum(log_probs)
        doutput = np.asarray(derivatives)

        if doutput.ndim == 1:
            return output, doutput

        return output, doutput.T

    def __repr__(self) -> str:
        distributions_repr = "; ".join([repr(d) for d in self._distributions_list])
        return f"{self.name}(distributions: [{distributions_repr}])"

    def marginal(self, position: int):
        """Return univariate marginal distribution of parameter with index 'position'."""
        return self._distributions_list[position]

    def check_consistent_transformation(self, transform: Transformation) -> None:
        """Independent distributions may use different transformations per dimension."""
        return

    def _transform(self, transform: Transformation) -> BaseDistribution | None:
        """Get the transformed distribution in the search space."""
        if (
            transform.n_parameters != self._n_parameters
            or len(transform.transformations) != self._n_parameters
            or any(t.n_parameters != 1 for t in transform.transformations)
        ):
            raise ValueError(
                "Each marginal in a JointDistribution requires a 1-parameter "
                f"transformation matching n_parameters ({self._n_parameters})."
            )
        return JointDistribution(
            *[
                d.get_transformed_distribution(t)
                for t, d in zip(
                    transform.transformations, self._distributions_list, strict=True
                )
            ]
        )


class MultivariateUniform(JointDistribution):
    """
    Represents a multivariate uniform distribution.

    .. deprecated::
        ``MultivariateUniform`` is deprecated and will be removed in a future
        release. Use :class:`JointDistribution` with :class:`Uniform` marginals
        instead.

    Parameters
    ----------
    bounds : numpy.ndarray
        The lower and upper bounds for the uniform distribution as an array
        with dimensions (2, n_parameters).
    """

    def __init__(self, bounds: np.ndarray):
        warnings.warn(
            "MultivariateUniform is deprecated and will be removed in a future "
            "release. Use JointDistribution with Uniform marginals instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        bounds = np.asarray(bounds)
        distributions = [
            Uniform(lower=bounds[0, i], upper=bounds[1, i])
            for i in range(bounds.shape[1])
        ]
        super().__init__(*distributions)
        self.properties = {
            "loc": bounds[0, :],
            "scale": bounds[1, :] - bounds[0, :],
        }


class MultivariateGaussian(BaseMultivariateDistribution):
    """
    Represents a multivariate Gaussian (normal) distribution with a
    given mean and covariance.

    Parameters
    ----------
    mean : numpy.ndarray
        The mean (µ) of the multivariate Gaussian distribution.
    covariance: numpy.ndarray
        The covariance matrix (Σ) of the multivariate Gaussian
        distribution. Note that what is called σ in 1D would be the
        square root of Σ here.
    """

    def __init__(self, mean: np.ndarray, covariance: np.ndarray):
        super().__init__(
            distribution=stats.multivariate_normal,
            properties={"mean": np.asarray(mean), "cov": np.asarray(covariance)},
            n_parameters=len(mean),
        )

    def support(self) -> np.ndarray:
        """Return the support as a numpy array of dimensions (2, n_parameters)."""
        return np.asarray([[-np.inf, np.inf]] * self._n_parameters).T

    def mean(self):
        return self.properties["mean"]

    def cov(self):
        return self.properties["cov"]

    def marginal(self, position: int):
        # Note that what is called σ in 1D is the square root of Σ here
        return Gaussian(
            mean=self.properties["mean"][position],
            sigma=np.sqrt(self.properties["cov"][position, position]),
        )

    def _transform(self, transform: Transformation) -> BaseDistribution | None:
        """Get the transformed distribution in the search space."""
        if all(isinstance(t, ScaledTransformation) for t in transform.transformations):
            mean = transform.to_search(self.properties["mean"])
            return MultivariateGaussian(
                mean=mean,
                covariance=transform.convert_covariance_matrix(
                    self.properties["cov"], mean
                ),
            )
        return None


class MultivariateLogNormal(BaseMultivariateDistribution):
    """
    Represents a multivariate log-normal distribution with a
    given mean and covariance of the normally distributed log(x).

    Parameters
    ----------
    mean_log_x : numpy.ndarray
        The mean (µ) of the multivariate Gaussian distribution of log(x).
    covariance_log_x: numpy.ndarray
        The covariance matrix (Σ) of the multivariate Gaussian
        distribution of log(x). Note that what is called σ in 1D would be the
        square root of Σ here.
    """

    def __init__(self, mean_log_x, covariance_log_x):
        super().__init__(distribution=None, n_parameters=len(mean_log_x))
        self.distribution_log_x = stats.multivariate_normal
        self.properties_log_x = {
            "mean": np.asarray(mean_log_x),
            "cov": np.asarray(covariance_log_x),
        }
        self.properties = self._get_properties()

    def _get_properties(self):
        """
        Method to compute the mean and covariance of x given the mean and
        covariance of log(x).
        """
        mean = np.zeros(self._n_parameters)
        for i in range(self._n_parameters):
            mean[i] = np.exp(
                self.properties_log_x["mean"][i]
                + 0.5 * self.properties_log_x["cov"][i, i]
            )
        covariance = np.zeros((self._n_parameters, self._n_parameters))
        for i in range(self._n_parameters):
            for j in range(self._n_parameters):
                covariance[i, j] = (
                    (np.exp(self.properties_log_x["cov"][i, j]) - 1) * mean[i] * mean[j]
                )

        return {"mean": mean, "cov": covariance}

    def support(self) -> np.ndarray:
        """Return the support as a numpy array of dimensions (2, n_parameters)."""
        return np.asarray([[0, np.inf]] * self._n_parameters).T

    def mean(self):
        return self.properties["mean"]

    def cov(self):
        return self.properties["cov"]

    def pdf(self, x):
        if np.any(x <= 0):
            return 0.0

        # change of variable
        log_x = np.log(x)

        # get pdf of normal distribution for transformed variable
        mvn_pdf = self.distribution_log_x.pdf(log_x, **self.properties_log_x)

        # determinant of the jacobian of the transformation
        jacobian = np.prod(x)

        return mvn_pdf / jacobian

    def logpdf(self, x):
        if np.any(x <= 0):
            return -np.inf

        # change of variable
        log_x = np.log(x)

        # use normal distribution to get logpdf of transformed variable
        mvn_logpdf = self.distribution_log_x.logpdf(log_x, **self.properties_log_x)

        # log of determinant of jacobian
        return mvn_logpdf - np.sum(log_x)

    def cdf(self, x):
        if np.any(x <= 0):
            return 0.0

        # change of variable
        log_x = np.log(x)

        # use normal distribution to get cdf of transformed variable
        return self.distribution_log_x.cdf(log_x, **self.properties_log_x)

    def rvs(self, size: int = 1, random_state: int | None = None):
        # use normal distribution of log(x) to compute rvs
        return np.exp(
            self.distribution_log_x.rvs(
                **self.properties_log_x, size=size, random_state=random_state
            )
        )

    def marginal(self, position: int):
        # determine marginal distribution based on properties of distribution of log(x)
        return LogNormal(
            mean_log_x=self.properties_log_x["mean"][position],
            sigma=np.sqrt(self.properties_log_x["cov"][position, position]),
        )

    def _transform(self, transform: Transformation) -> BaseDistribution | None:
        """Get the transformed distribution in the search space."""
        if all(isinstance(t, LogTransformation) for t in transform.transformations):
            return MultivariateGaussian(
                mean=self.properties_log_x["mean"],
                covariance=self.properties_log_x["cov"],
            )
        return None


class MarginalDistribution(Distribution):
    """
    Represents a univariate marginal distribution of a pybop.BaseMultivariateDistribution.
    Relies on the "marginal" method of the multivariate distribution.

    Sub-class of `pybop.Distribution` with the additional properties
    "parent_distribution" and "position"

    Parameters
    ----------
    parent_distribution: pybop.BaseMultivariateDistribution
        A multivariate distribution
    position: int
        position of the parameter for which to create the marginal distribution
    """

    def __init__(
        self, parent_distribution: BaseMultivariateDistribution, position: int
    ):
        # Get marginal distribution and initialise parent class
        distribution = parent_distribution.marginal(position)
        super().__init__(distribution=distribution)

        # add additional properties
        self._position = position
        self.parent_distribution = parent_distribution

    @property
    def position(self) -> int:
        return self._position

    def get_transformed_distribution(
        self, transform: Transformation
    ) -> BaseDistribution | None:
        """
        Get the transformed distribution in the search space, by first transforming the
        parent distribution and then fetching the marginal distribution.
        """
        if isinstance(self.parent_distribution, JointDistribution) and not isinstance(
            transform, ComposedTransformation
        ):
            n_params = self.parent_distribution.n_parameters
            pos = self._position if self._position >= 0 else self._position + n_params
            transforms = [
                transform if i == pos else IdentityTransformation()
                for i in range(n_params)
            ]
            transformed_parent_distribution = (
                self.parent_distribution.get_transformed_distribution(
                    ComposedTransformation(transforms)
                )
            )
        else:
            transformed_parent_distribution = (
                self.parent_distribution.get_transformed_distribution(transform)
            )
        return MarginalDistribution(transformed_parent_distribution, self._position)

    def __repr__(self) -> str:
        return f"Marginal, position {self.position}, parent {self.parent_distribution.__repr__()}"
