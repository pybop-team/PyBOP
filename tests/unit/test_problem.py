import numpy as np
import pybamm
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import pybop
from pybop.simulators.base_simulator import BaseSimulator


class TestProblem:
    """
    A class to test the problem class.
    """

    pytestmark = pytest.mark.unit

    @pytest.fixture
    def model(self):
        return pybamm.lithium_ion.SPM()

    @pytest.fixture
    def parameters(self):
        return {
            "Negative particle radius [m]": pybop.Parameter(
                distribution=pybop.Gaussian(2e-05, 0.1e-5, truncated_at=[1e-6, 5e-5])
            ),
            "Positive particle radius [m]": pybop.Parameter(
                distribution=pybop.Gaussian(0.5e-05, 0.1e-5, truncated_at=[1e-6, 5e-5])
            ),
        }

    @pytest.fixture
    def submesh_config(self, model):
        submesh_types = model.default_submesh_types
        spatial_methods = model.default_spatial_methods
        submesh_types.update(
            {
                "negative particle": pybamm.SymbolicUniform1DSubMesh,
                "positive particle": pybamm.SymbolicUniform1DSubMesh,
            }
        )
        spatial_methods.update(
            {
                "negative particle": pybamm.FiniteVolume(),
                "positive particle": pybamm.FiniteVolume(),
            }
        )
        return {"submesh_types": submesh_types, "spatial_methods": spatial_methods}

    @pytest.fixture
    def experiment(self):
        return pybamm.Experiment(
            [
                "Discharge at 1C for 5 minutes (1 second period)",
                "Rest for 2 minutes (1 second period)",
                "Charge at 1C for 5 minutes (1 second period)",
                "Rest for 2 minutes (1 second period)",
            ]
            * 2
        )

    @pytest.fixture
    def dataset(self, model, experiment):
        x0 = np.array([2e-5, 0.5e-5])
        parameter_values = model.default_parameter_values
        parameter_values.update(
            {
                "Negative particle radius [m]": x0[0],
                "Positive particle radius [m]": x0[1],
            }
        )
        solution = pybamm.Simulation(
            model, parameter_values=parameter_values, experiment=experiment
        ).solve()
        return pybop.import_pybamm_solution(solution)

    def test_base_problem(self, parameters, model, dataset):
        # Construct Problem
        pybop.Problem()

    @pytest.fixture
    def simulator(self, parameters, dataset, model, submesh_config):
        parameter_values = model.default_parameter_values
        parameter_values.update(parameters)
        return pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=dataset,
            initial_state={"Initial open-circuit voltage [V]": 4.0},
            **submesh_config,
        )

    def test_multiprocessing(self, simulator, dataset):
        cost = pybop.MeanAbsoluteError(dataset)
        problem = pybop.Problem(simulator, cost)

        list_inputs = [
            problem.parameters.to_dict([1e-5 * i, 1e-5 * i]) for i in range(1, 5)
        ]

        # Evaluate serially
        sols = [problem(inputs) for inputs in list_inputs]

        # Evaluate in parallel
        sols_mp = problem(list_inputs)

        # check they are the same
        for sol, sol_mp in zip(sols, sols_mp, strict=False):
            assert_allclose(sol, sol_mp, atol=1e-12)

    def test_fitting_problem(self, simulator, dataset):
        cost = pybop.MeanAbsoluteError(dataset)
        problem = pybop.Problem(simulator, cost)

        # Test get target
        target_data = problem.target_data["Voltage [V]"]
        assert_array_equal(target_data, dataset["Voltage [V]"])

        # Test set target
        dataset["Voltage [V]"] = pybop.add_noise(dataset["Voltage [V]"], 0.05)
        cost.set_target("Voltage [V]", dataset)
        problem = pybop.Problem(simulator, cost)

        # Assert
        target_data = problem.target_data["Voltage [V]"]
        assert_array_equal(target_data, dataset["Voltage [V]"])

        # Test model.evaluate
        inputs = problem.parameters.to_dict([1e-5, 1e-5])
        problem.simulate(inputs)

        # Test try-except
        problem.verbose = True
        inputs = problem.parameters.to_dict([0.0, 0.0])
        out = problem.simulate(inputs)
        assert not np.isfinite(out["Voltage [V]"].data)

    def test_fitting_problem_eis(self, parameters, submesh_config):
        model = pybamm.lithium_ion.SPM()
        dataset = pybop.Dataset(
            {
                "Frequency [Hz]": np.logspace(-4, 5, 30),
                "Current [A]": np.ones(30) * 0.0,
                "Impedance [Ohm]": np.ones(30) * 0.0,
            },
            domain="Frequency [Hz]",
        )

        # Construct Problem
        parameter_values = model.default_parameter_values
        parameter_values.update(parameters)
        simulator = pybop.pybamm.EISSimulator(
            model,
            parameter_values=parameter_values,
            initial_state={"Initial open-circuit voltage [V]": 4.0},
            f_eval=dataset["Frequency [Hz]"],
            **submesh_config,
        )
        cost = pybop.MeanAbsoluteError(dataset, target=["Impedance [Ohm]"])
        problem = pybop.Problem(simulator, cost)
        assert problem.domain == "Frequency [Hz]"

        # Test try-except
        problem.verbose = True
        inputs = problem.parameters.to_dict([0.0, 0.0])
        out = problem.simulate(inputs)
        assert not np.isfinite(out["Impedance [Ohm]"].data)

    def test_multi_fitting_problem(self, model, parameters, dataset, submesh_config):
        parameter_values = model.default_parameter_values
        parameter_values.update(parameters)
        simulator = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=dataset,
            **submesh_config,
        )
        cost = pybop.MeanAbsoluteError(dataset)
        problem_1 = pybop.Problem(simulator, cost)

        # Generate a second fitting problem
        experiment = pybamm.Experiment(
            ["Discharge at 1C for 5 minutes (1 second period)"]
        )
        solution = pybamm.Simulation(model, experiment=experiment).solve(
            initial_soc=0.8
        )
        dataset_2 = pybop.import_pybamm_solution(solution)
        simulator = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=dataset_2,
            **submesh_config,
        )
        cost_2 = pybop.MeanAbsoluteError(dataset_2)
        problem_2 = pybop.Problem(simulator, cost_2)
        combined_problem = pybop.MetaProblem(problem_1, problem_2, weights=[0.1, 1.0])

        assert isinstance(combined_problem._simulator, BaseSimulator)
        out = combined_problem([1e-5, 1e-5])
        assert isinstance(out, float)
        out1 = problem_1([1e-5, 1e-5])
        out2 = problem_2([1e-5, 1e-5])
        np.testing.assert_allclose(out, 0.1 * out1 + out2)

    def test_design_problem(self, parameters, experiment, model, submesh_config):
        parameter_values = model.default_parameter_values
        pybop.pybamm.set_formation_concentrations(parameter_values)
        parameter_values.update(parameters)

        # Construct Problem
        simulator = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=experiment,
            initial_state={"Initial SoC": 0.7},
            **submesh_config,
        )
        problem = pybop.Problem(simulator)

        # Test evaluation
        inputs = problem.parameters.to_dict([1e-5, 1e-5])
        problem.simulate(inputs)
        inputs = problem.parameters.to_dict([3e-5, 3e-5])
        problem.simulate(inputs)

    def test_problem_construct_with_model_predict(
        self, parameters, model, dataset, submesh_config
    ):
        parameter_values = model.default_parameter_values
        parameter_values.update(parameters)

        # Construct model and predict
        simulator = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=np.linspace(0, 10, 100),
            **submesh_config,
        )
        inputs = simulator.parameters.to_dict([1e-5, 1e-5])
        out = simulator.solve(inputs)

        # Test problem evaluate
        cost = pybop.MeanAbsoluteError(dataset)
        problem = pybop.Problem(simulator, cost)
        problem_out = problem.simulate(inputs)
        assert_allclose(
            out["Voltage [V]"].data, problem_out["Voltage [V]"].data, atol=1e-6
        )

        inputs = problem.parameters.to_dict([2e-5, 2e-5])
        problem_output = problem.simulate(inputs)
        with pytest.raises(AssertionError):
            assert_allclose(
                out["Voltage [V]"].data,
                problem_output["Voltage [V]"].data,
                atol=1e-6,
            )
