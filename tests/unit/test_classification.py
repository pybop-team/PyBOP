import numpy as np
import pybamm
import pytest

import pybop
from pybop.costs.evaluation import Evaluation


class SeparableParaboloidProblem(pybop.Problem):
    """
    Simple paraboloid cost:
        f(x) = (x0 - c0)**2 + (x1 - c1)**2 + c
    """

    def __init__(self, centre: np.ndarray, c: float = 0.0):
        super().__init__(simulator=None, cost=None)
        self._parameters = pybop.Parameters(
            {
                "x0": pybop.Parameter(bounds=[-10, 10]),
                "x1": pybop.Parameter(bounds=[-10, 10]),
            }
        )
        self.c0 = centre[0]
        self.c1 = centre[1]
        self.c = float(c)

    def evaluate_batch(self, inputs, calculate_sensitivities=False):
        val = []
        for x in inputs:
            val.append((x["x0"] - self.c0) ** 2 + (x["x1"] - self.c1) ** 2 + self.c)
        return Evaluation(values=np.array(val))


class TestClassifier:
    """
    A class to test the classification of different optimisation results.
    """

    pytestmark = pytest.mark.unit

    @pytest.fixture(params=[np.asarray([0.0, 0.0]), np.asarray([0.05, 0.05])])
    def result(self, request):
        """
        Build a result where result.x is the true minimiser (the paraboloid centre).
        That ensures classify_using_hessian computes a finite Hessian and eigenvalues.
        """
        centre = np.asarray(request.param, dtype=float)
        problem = SeparableParaboloidProblem(centre=centre, c=1.0)  # small offset c

        logger = pybop.Logger(minimising=True)
        logger.iteration = 1
        logger.extend_log(
            x_search=[centre],
            x_model=[centre],
            cost=problem.evaluate(centre).values,
        )
        return pybop.Result(problem=problem, logger=logger, time=1.0)

    def test_classify_paraboloid_minimum_and_grid(self, result):
        dx = np.asarray([1e-3, 1e-3])
        steps = 3

        info = pybop.classify_using_hessian(result, dx=dx, cost_tolerance=1e-8)
        pybop.plot_hessian_eigenvectors(info, steps=steps)

        # Basic structure checks
        assert isinstance(info, dict)
        assert info["cfd_hessian"].shape == (2, 2)
        assert info["eigenvalues"].shape == (2,)
        assert info["eigenvectors"].shape == (2, 2)
        assert info["x"].shape == (2,)
        assert info["dx"].shape == (2,)
        assert isinstance(info["names"], list) and len(info["names"]) == 2
        assert isinstance(info["best_cost"], float)
        assert isinstance(info["span0"], tuple) and len(info["span0"]) == 2
        assert isinstance(info["span1"], tuple) and len(info["span1"]) == 2

        # Grid checks: a finite paraboloid evaluates to finite values everywhere
        assert info["Z"].shape == (steps, steps)
        assert np.isfinite(info["Z"]).all()

        # Hessian should be finite and symmetric (within numerical tolerance)
        H = info["cfd_hessian"]
        assert np.isfinite(H).all()
        assert np.allclose(H, H.T, atol=1e-8)

        # Eigenvalues are sorted ascending and finite
        evals = info["eigenvalues"]
        assert evals[0] <= evals[1]
        assert np.isfinite(evals).all()

        # Because the paraboloid is convex and result.x is the minimiser, expect a minimum
        assert "minimum" in info["message"].lower()

    def test_near_bounds(self):
        dx = np.asarray([0.2, 0.2])

        # construct result within 'dx' of upper boundary
        centre = np.asarray([0.0, 0.0], dtype=float)
        problem = SeparableParaboloidProblem(centre=centre, c=1.0)
        logger = pybop.Logger(minimising=True)
        logger.iteration = 1
        logger.extend_log(
            x_search=[np.asarray([9.9, 0.0])],
            x_model=[np.asarray([9.9, 0.0])],
            cost=problem.evaluate([9.9, 0.0]).values,
        )
        result = pybop.Result(problem=problem, logger=logger, time=1.0)

        # check message text
        info = pybop.classify_using_hessian(result, dx=dx, cost_tolerance=1e-8)
        assert (
            info["message"]
            == "The optimiser has not converged to a stationary point. The result is near the upper bound of x0."
        )

        # construct result within 'dx' of lower boundary
        logger = pybop.Logger(minimising=True)
        logger.iteration = 1
        logger.extend_log(
            x_search=[np.asarray([-9.9, 0.0])],
            x_model=[np.asarray([-9.9, 0.0])],
            cost=problem.evaluate([-9.9, 0.0]).values,
        )
        result = pybop.Result(problem=problem, logger=logger, time=1.0)

        # check message text
        info = pybop.classify_using_hessian(result, dx=dx, cost_tolerance=1e-8)
        assert (
            info["message"]
            == "The optimiser has not converged to a stationary point. The result is near the lower bound of x0."
        )

    @pytest.fixture
    def problem(self):
        model = pybamm.equivalent_circuit.Thevenin()
        experiment = pybamm.Experiment(
            [
                "Discharge at 0.5C for 2 minutes (4 seconds period)",
                "Charge at 0.5C for 2 minutes (4 seconds period)",
            ]
        )
        solution = pybamm.Simulation(model, experiment=experiment).solve()
        dataset = pybop.import_pybamm_solution(
            solution, variables=["Time [s]", "Current [A]", "Voltage [V]"]
        )

        parameter_values = model.default_parameter_values
        parameter_values.update(
            {"R0 [Ohm]": pybop.Parameter(pybop.Uniform(lower=0.001, upper=0.1))}
        )
        simulator = pybop.pybamm.Simulator(
            model, parameter_values=parameter_values, protocol=dataset
        )
        cost = pybop.SumSquaredError(dataset)
        return pybop.Problem(simulator, cost)

    def test_classify_using_hessian_invalid(self, problem):
        logger = pybop.Logger(minimising=True)
        logger.iteration = 1
        logger.extend_log(
            x_search=[np.asarray([1e-3])],
            x_model=[np.asarray([1e-3])],
            cost=[problem(np.asarray([1e-3]))],
        )
        result = pybop.Result(problem=problem, logger=logger, time=1.0)

        with pytest.raises(
            ValueError,
            match="The function classify_using_hessian currently only works"
            " in the case of 2 parameters, and dx must have the same length as x.",
        ):
            pybop.classify_using_hessian(result)
