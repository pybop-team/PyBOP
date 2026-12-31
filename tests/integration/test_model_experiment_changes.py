import numpy as np
import pybamm
import pytest

import pybop


class TestModelAndExperimentChanges:
    """
    A class to test that different inputs return different outputs.
    """

    pytestmark = pytest.mark.integration

    @pytest.fixture(
        params=[
            [
                {
                    "Negative particle radius [m]": pybop.Parameter(  # geometric parameter
                        distribution=pybop.Gaussian(
                            6e-06, 0.1e-6, truncated_at=[1e-6, 9e-6]
                        ),
                        initial_value=5.86e-6,
                    ),
                },
                {"Negative particle radius [m]": 5.86e-6},
            ],
            [
                {
                    "Positive particle diffusivity [m2.s-1]": pybop.Parameter(  # non-geometric parameter
                        distribution=pybop.Gaussian(
                            3.43e-15, 1e-15, truncated_at=[1e-15, 5e-15]
                        ),
                        initial_value=4e-15,
                    ),
                },
                {"Positive particle diffusivity [m2.s-1]": 4e-15},
            ],
        ]
    )
    def parameters_and_inputs(self, request):
        return request.param

    @pytest.fixture
    def model(self):
        return pybamm.lithium_ion.SPM()

    @pytest.fixture
    def spatial_options(self, model):
        # Use symbolic meshes with geometric parameters
        spatial_options = {
            "submesh_types": model.default_submesh_types,
            "spatial_methods": model.default_spatial_methods,
        }
        for option, value in {
            "submesh_types": pybamm.SymbolicUniform1DSubMesh,
            "spatial_methods": pybamm.FiniteVolume(),
        }.items():
            for key in spatial_options[option].keys():
                if key.startswith("negative") and key.endswith("particle"):
                    spatial_options[option][key] = value
        return spatial_options

    def test_joint_radius_and_diffusivity_fit(self, model, spatial_options):
        # Use opposite electrodes to reduce coupling through the diffusion time R²/D.
        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values["Current function [A]"] = 5.0
        radius = "Negative particle radius [m]"
        diffusivity = "Positive particle diffusivity [m2.s-1]"
        truth = {name: parameter_values[name] for name in (radius, diffusivity)}
        t_eval = np.linspace(0, 900, 31)
        solution = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            solver=pybop.pybamm.RecommendedSolver(),
            **spatial_options,
        ).solve(t_eval, t_interp=t_eval)
        dataset = pybop.import_pybamm_solution(solution)

        # Scale both search coordinates to [0, 1] despite their different units.
        for name, factor in [(radius, 0.8), (diffusivity, 1.2)]:
            bounds = [0.7 * truth[name], 1.3 * truth[name]]
            parameter_values[name] = pybop.Parameter(
                bounds=bounds,
                initial_value=factor * truth[name],
                transformation=pybop.UnitHyperCube(*bounds),
            )
        simulator = pybop.pybamm.Simulator(
            model, parameter_values=parameter_values, protocol=t_eval, **spatial_options
        )
        problem = pybop.Problem(simulator, pybop.RootMeanSquaredError(dataset))
        options = pybop.SciPyMinimizeOptions(
            method="Nelder-Mead", jac=False, maxiter=100
        )
        result = pybop.SciPyMinimize(problem, options=options).run()

        assert result.best_cost < 1e-5  # 10 microvolts for noise-free data
        # An absolute tolerance would mask errors in a diffusivity of order 1e-15.
        for name, value in truth.items():
            assert result.best_inputs[name] == pytest.approx(value, rel=0.01, abs=0)

    def test_changing_experiment(self, parameters_and_inputs, model, spatial_options):
        parameters, inputs = parameters_and_inputs
        # Change the experiment and check that the results are different.

        parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values.update(inputs)
        initial_state = {"Initial SoC": 0.5}

        parameter_values.update(parameters)

        t_eval = np.arange(0, 3600, 2)  # Default 1C discharge to cut-off voltage
        simulator_1 = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            initial_state=initial_state,
            protocol=t_eval,
            **spatial_options,
        )
        solution_1 = simulator_1.solve(inputs)
        cost_1 = self.final_cost(simulator_1, solution_1)

        experiment = pybamm.Experiment(["Charge at 1C until 4.1 V (2 seconds period)"])
        simulator_2 = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            initial_state=initial_state,
            protocol=experiment,
            **spatial_options,
        )
        solution_2 = simulator_2.solve(inputs)
        cost_2 = self.final_cost(simulator_2, solution_2)

        with np.testing.assert_raises(AssertionError):
            np.testing.assert_array_equal(
                solution_1["Voltage [V]"].data,
                solution_2["Voltage [V]"].data,
            )

        # The datasets are not corrupted so the costs should be zero
        np.testing.assert_allclose(cost_1, 0, atol=1e-5)
        np.testing.assert_allclose(cost_2, 0, atol=1e-5)

    def test_changing_model(self, parameters_and_inputs, model, spatial_options):
        # Change the model and check that the results are different.

        parameter_values = pybamm.ParameterValues("Chen2020")
        parameters, inputs = parameters_and_inputs
        parameter_values.update(inputs)
        initial_state = {"Initial SoC": 0.5}
        experiment = pybamm.Experiment(["Charge at 1C until 4.1 V (30 seconds period)"])

        parameter_values.update(parameters)
        simulator_1 = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=experiment,
            initial_state=initial_state,
            **spatial_options,
        )
        solution_1 = simulator_1.solve(inputs)
        cost_1 = self.final_cost(simulator_1, solution_1)

        model = pybamm.lithium_ion.SPMe()
        simulator_2 = pybop.pybamm.Simulator(
            model,
            parameter_values=parameter_values,
            protocol=experiment,
            initial_state=initial_state,
            **spatial_options,
        )
        solution_2 = simulator_2.solve(inputs)
        cost_2 = self.final_cost(simulator_2, solution_2)

        with np.testing.assert_raises(AssertionError):
            np.testing.assert_array_equal(
                solution_1["Voltage [V]"].data,
                solution_2["Voltage [V]"].data,
            )

        # The datasets are not corrupted so the costs should be zero
        np.testing.assert_allclose(cost_1, 0, atol=1e-5)
        np.testing.assert_allclose(cost_2, 0, atol=1e-5)

    def final_cost(self, simulator, solution):
        # Compute the cost corresponding to a particular solution
        dataset = pybop.import_pybamm_solution(solution)
        cost = pybop.RootMeanSquaredError(dataset)
        problem = pybop.Problem(simulator, cost)
        optim = pybop.NelderMead(problem)
        result = optim.run()
        return result.best_cost

    def test_multi_fitting_problem(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        ground_truth = parameter_values[
            "Negative electrode active material volume fraction"
        ]

        model_1 = pybamm.lithium_ion.SPM()
        experiment_1 = pybamm.Experiment(
            ["Discharge at 0.5C for 5 minutes (10 seconds period)"]
        )
        dataset_1 = self.get_data(model_1, parameter_values, experiment_1)

        parameter_values.update(
            {
                "Negative electrode active material volume fraction": pybop.Parameter(
                    distribution=pybop.Gaussian(0.68, 0.05)
                )
            }
        )
        submesh_types = model_1.default_submesh_types
        submesh_types.update({"negative electrode": pybamm.SymbolicUniform1DSubMesh})
        simulator_1 = pybop.pybamm.Simulator(
            model_1,
            parameter_values=parameter_values,
            protocol=dataset_1,
            submesh_types=submesh_types,
        )

        parameter_values.update(
            {"Negative electrode active material volume fraction": ground_truth}
        )
        model_2 = pybamm.lithium_ion.SPMe()
        experiment_2 = pybamm.Experiment(
            ["Discharge at 1C for 3 minutes (10 seconds period)"]
        )
        dataset_2 = self.get_data(model_2, parameter_values, experiment_2)

        parameter_values.update(
            {
                "Negative electrode active material volume fraction": pybop.Parameter(
                    distribution=pybop.Gaussian(0.68, 0.05)
                )
            }
        )
        submesh_types = model_2.default_submesh_types
        submesh_types.update(
            {
                "negative electrode": pybamm.SymbolicUniform1DSubMesh,
                "separator": pybamm.SymbolicUniform1DSubMesh,
                "positive electrode": pybamm.SymbolicUniform1DSubMesh,
            }
        )
        simulator_2 = pybop.pybamm.Simulator(
            model_2,
            parameter_values=parameter_values,
            protocol=dataset_2,
            submesh_types=submesh_types,
        )

        # Define a problem for each dataset and combine them into one
        cost_1 = pybop.RootMeanSquaredError(dataset_1)
        cost_2 = pybop.RootMeanSquaredError(dataset_2)
        problem_1 = pybop.Problem(simulator_1, cost_1)
        problem_2 = pybop.Problem(simulator_2, cost_2)
        problem = pybop.MetaProblem(problem_1, problem_2)

        # Test with a gradient and non-gradient-based optimiser
        for optimiser in [pybop.SNES, pybop.IRPropMin]:
            options = pybop.PintsOptions(
                max_iterations=100, max_unchanged_iterations=30
            )
            optim = optimiser(problem, options=options)
            result = optim.run()
            np.testing.assert_allclose(result.x, ground_truth, atol=2e-5)
            np.testing.assert_allclose(result.best_cost, 0, atol=3e-5)

    def get_data(self, model, parameter_values, experiment):
        solution = pybamm.Simulation(
            model,
            parameter_values=parameter_values,
            experiment=experiment,
            solver=pybop.pybamm.RecommendedSolver(),
        ).solve()
        return pybop.import_pybamm_solution(solution)
