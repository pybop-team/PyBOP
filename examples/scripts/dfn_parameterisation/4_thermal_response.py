import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pybamm
import scienceplots  # noqa: F401

import pybop
from pybop.applications.utils import (
    filter_with_preceding_row,
    get_cells,
    get_ocv_function,
    shift_ocv_to,
)

"""
Our data is stored in this folder structure:
examples/data
    - {Battery type}
        - {Cell type}
            - {Cell_number}
                - {Procedure}.parquet
                - metadata.json

Our temperature experiment consists of nested cycles of the following steps:
0. Charge at C/2 for 12 minutes
1. Rest for 4 hours
2. Charge at 1C for 50 seconds
3. Discharge at 1C for 50 seconds
4. Rest for 1 hour

For each full-cell, estimate the thermal parameters by fitting the temperature experiment.
"""

parser = argparse.ArgumentParser()
parser.add_argument("--draft", action="store_true", help="Draft mode")
parser.add_argument("--show-plots", action="store_true", help="Show plots")
parser.add_argument("--fig-format", type=str, default="png", help="Figure format")
args = parser.parse_args()

plt.style.use("science")

if args.draft:
    plt.rcParams.update({"text.usetex": False})
    maxiter = 5
else:
    maxiter = 250

# Options
OCP_type = "pOCP"
kelvin = 273.15

for cell in get_cells():
    cell_label = cell.info["Cell label"]
    cell_type = cell.info["Cell type"]
    cell_path = Path(__file__).parent / "results" / cell_type / cell_label

    """ Choose the charge branch for now. Later decide how to deal with hysteresis """
    direction = "charge"

    # Load parameters
    with open(cell_path / f"params_{direction}.pickle", "rb") as file:
        param = pickle.load(file)

    # Fit the DC voltages to the OCV function to obtain SOC, assume evenly spaced
    # but allow a small voltage offset between initial (rest) voltage and OCV
    procedure = cell.procedure["Temperature"]
    N_cycles = procedure.experiment("Temperature experiment").cycle_info[0][-1]
    voltage_points = np.zeros(N_cycles)
    charge_throughput = np.zeros(N_cycles)
    for i in range(N_cycles):
        d = pybop.import_pyprobe_result(
            procedure.experiment("Temperature experiment").cycle(i).rest(0),
            variables=[
                "Time [s]",
                "Current [A]",
                "Voltage [V]",
                "Discharge capacity [A.h]",
                "Surface temperature [degC]",
            ],
            column_names=[
                "Time [s]",
                "Current [A]",
                "Voltage [V]",
                "Capacity [Ah]",
                "Temperature [degC]",
            ],
        )
        voltage_points[i] = d["Voltage [V]"][-1]
        charge_throughput[i] = d["Discharge capacity [A.h]"][-1]

    # Define the thermal model
    model = pybop.lithium_ion.CellTemperature()
    model_param = pybamm.ParameterValues(param)
    model_param.update(
        {
            "Negative electrode OCP entropic change [V.K-1]": (
                -pybamm.Parameter("OCV entropic change [V.K-1]") / 2
            ),
            "Positive electrode OCP entropic change [V.K-1]": (
                pybamm.Parameter("OCV entropic change [V.K-1]") / 2
            ),
        }
    )

    # Plot the given OCV
    fig_v, ax_v = plt.subplots(1, 1, figsize=(5, 3), dpi=300)
    ax_v.set_title(cell_type)
    ax_v.set_xlabel("State of charge")
    ax_v.set_ylabel("Voltage [V]")
    soc = np.linspace(0, 1, 501)
    ocv_function = get_ocv_function(model_param, OCP_type)
    ax_v.plot(soc, ocv_function(soc), ls="--", label="Pseudo OCV")

    # Shift the OCV to match the voltage points
    naive_soc = 0.1 + 0.8 * (charge_throughput[0] - charge_throughput) / (
        charge_throughput[0] - charge_throughput[-1]
    )
    shift_param, SOC_vec, _ = shift_ocv_to(
        voltage_points, model_param, naive_soc, OCP_type
    )

    # Validate the alignment by plotting
    ax_v.scatter(SOC_vec, voltage_points, marker="o", label="Temperature points")
    ocv_function = get_ocv_function(shift_param, OCP_type)
    ax_v.plot(soc, ocv_function(soc), label="OCV")
    ax_v.legend()
    fig_v.savefig(
        cell_path / f"{cell_label}_thermal_points.{args.fig_format}",
        pil_kwargs={"compression": "tiff_lzw"},  # for tif format only
    )

    # Define the OCP functions
    for electrode in ["Positive electrode", "Negative electrode"]:
        model_param[f"{electrode} OCP [V]"] = shift_param[f"{electrode} {OCP_type} [V]"]

    # Define parameters that are fixed over state of charge
    cell_thermal_mass = pybop.Parameter(initial_value=50, bounds=[0, 200])
    surface_thermal_mass = pybop.Parameter(initial_value=50, bounds=[0, 200])
    cell_heat_transfer = pybop.Parameter(initial_value=0.25, bounds=[0, 1])
    surface_heat_transfer = pybop.Parameter(initial_value=0.25, bounds=[0, 1])
    noise_variance = pybop.Parameter(initial_value=9e-2, bounds=[3e-2, 12e-2])

    datasets = []
    problems = []
    for i in range(N_cycles):
        dataset = pybop.import_pyprobe_result(
            filter_with_preceding_row(
                procedure, experiment="Temperature experiment", cycle=i
            ),
            variables=[
                "Time [s]",
                "Current [A]",
                "Voltage [V]",
                "Discharge capacity [A.h]",
                "Surface temperature [degC]",
            ],
            column_names=[
                "Time [s]",
                "Current [A]",
                "Voltage [V]",
                "Capacity [Ah]",
                "Temperature [degC]",
            ],
        )
        time = dataset["Time [s]"] - dataset["Time [s]"][0]
        indices = np.where((15000 <= time) & (time <= 22200))[0]
        dataset = dataset.get_subset(indices)
        dataset["Surface temperature [K]"] = (
            dataset["Surface temperature [degC]"] + kelvin
        )

        # Get the initial temperature from the data
        time = dataset["Time [s]"] - dataset["Time [s]"][0]
        rest = np.where((dataset["Current [A]"] == 0) & (time <= 120))[0]
        initial_temperature = np.mean(dataset["Surface temperature [K]"][rest])

        # Add the thermal parameters
        param_i = model_param.copy()
        param_i.update(
            {
                "Initial temperature [K]": initial_temperature,
                "Ambient temperature [K]": initial_temperature,
                "Cell thermal mass [J/K]": cell_thermal_mass,
                "Surface thermal mass [J/K]": surface_thermal_mass,
                "Cell heat transfer coefficient [W/K]": cell_heat_transfer,
                "Surface heat transfer coefficient [W/K]": surface_heat_transfer,
                f"OCV entropic change coefficient {i} [V.K-1]": pybop.Parameter(
                    initial_value=0, bounds=[-5e-3, 5e-3]
                ),
                "OCV entropic change [V.K-1]": pybamm.Parameter(
                    f"OCV entropic change coefficient {i} [V.K-1]"
                ),
            },
        )

        # Set the initial SoC and the protocol
        param_i["Initial SoC"] = SOC_vec[i]
        input_data = pybop.generate_consistent_current(dataset)
        input_data = pybop.downsample_constant_current(dataset)
        print(f"Downsampled {len(dataset)} to {len(input_data)} points")
        param_i["Current function [A]"] = pybop.Interpolant(
            input_data["Time [s]"], input_data["Current [A]"], name="Current function"
        )
        param_i["Voltage function [V]"] = pybop.Interpolant(
            dataset["Time [s]"], dataset["Voltage [V]"], name="Voltage function"
        )

        # Set up an optimisation problem
        simulator = pybop.pybamm.Simulator(
            model,
            parameter_values=param_i,
            protocol=(input_data["Time [s]"], dataset["Time [s]"]),
        )
        cost = pybop.GaussianLogLikelihood(
            dataset,
            target="Surface temperature [K]",
            sigma=[noise_variance],
        )  # , weighting="domain")
        problem = pybop.Problem(simulator=simulator, cost=cost)

        datasets.append(dataset)
        problems.append(problem)

    # Provide cell-specific initial values
    if cell_type == "LithiumWerks M1B":
        initial_values = [  # C08
            2.51393857e01,
            3.73929329e01,
            3.75222415e-01,
            3.63262423e-01,
            -6.70476306e-04,
            6.30300853e-02,
            -5.71904015e-04,
            -3.29475505e-04,
            -3.47680455e-04,
            -2.48196818e-04,
            -2.24867118e-04,
            -3.29316032e-04,
            -1.70694480e-04,
            -3.38297157e-04,
        ]
    elif cell_type == "Molicel P45B":
        initial_values = [  # C07
            1.39911544e00,
            1.60002233e02,
            4.00528554e-02,
            7.35671828e-01,
            -1.26689415e-03,
            6.66602520e-02,
            -9.75705671e-04,
            -9.02100917e-04,
            -7.62938705e-04,
            -7.03554067e-04,
            -7.95537360e-04,
            -7.41038562e-04,
            -7.32203910e-04,
            -8.51003630e-04,
        ]
    elif cell_type == "LG M50 Synthetic":
        initial_values = [
            5.36776151e00,
            4.12496869e01,
            8.91127348e-02,
            5.91579960e-02,
            -1.84982383e-04,
            1.19961822e-01,
            1.35556488e-03,
            1.08638121e-03,
            1.15094043e-03,
            8.46009770e-04,
            1.02051378e-03,
            9.32622846e-04,
            -5.01299959e-04,
            -6.79418878e-05,
        ]
    elif cell_type == "Enertech SPB655060 Synthetic":
        initial_values = [
            3.90915486e-02,
            4.22716202e01,
            6.68097610e-01,
            2.17611201e-01,
            -5.27194318e-04,
            3.08884186e-02,
            -4.79109325e-04,
            -3.74916895e-04,
            -3.06565715e-04,
            -2.56265673e-04,
            -2.53080284e-04,
            -2.11944158e-04,
            -1.60820761e-04,
            -9.44515760e-05,
        ]
    else:
        initial_values = None

    # Optimise all the cycles together
    meta_problem = pybop.MetaProblem(*problems, weights=1e-4 * np.ones(len(problems)))
    if initial_values is not None:
        meta_problem.parameters.update(initial_values=initial_values)
    options = pybop.SciPyMinimizeOptions(method="trust-constr", maxiter=maxiter)
    optim = pybop.SciPyMinimize(meta_problem, options=options)
    result = optim.run()
    print(result)
    inputs = result.best_inputs

    init_soc = np.zeros(N_cycles)
    init_temperature = np.zeros(N_cycles)
    entropic_change = np.zeros(N_cycles)
    rmse_K = np.zeros(N_cycles)
    for i, (dataset, problem) in enumerate(zip(datasets, problems, strict=False)):
        # Simulate the best fit parameters
        solution = problem.simulate(inputs)

        # Plot the simulation versus the data
        fig, ax = plt.subplots(1, 1, figsize=(5, 3), dpi=300)
        ax.set_title(f"{cell_type}, Thermal cycle {i}")
        t0 = dataset["Time [h]"][0]
        ax.scatter(
            dataset["Time [h]"] - t0,
            dataset["Surface temperature [degC]"],
            marker=".",
            s=2,
            color="tab:red",
            label="Data",
        )
        ax.plot(
            solution["Time [s]"].data / 3600 - t0,
            solution["Surface temperature [K]"].data - kelvin,
            color="black",
            label="Simulation",
        )
        ax.set_xlabel("Time [h]")
        ax.set_ylabel("Temperature [degC]")
        ax.legend()
        plt.grid(True)
        fig.savefig(
            cell_path / f"{cell_label}_thermal_response_{i:02d}.{args.fig_format}",
            pil_kwargs={"compression": "tiff_lzw"},  # for tif format only
        )

        init_soc[i] = problem.simulator.parameter_values["Initial SoC"]
        init_temperature[i] = problem.simulator.parameter_values[
            "Initial temperature [K]"
        ]
        entropic_change[i] = inputs[f"OCV entropic change coefficient {i} [V.K-1]"]
        cost = pybop.RootMeanSquaredError(
            dataset, target="Surface temperature [K]", weighting="domain"
        )
        rmse_K[i] = cost.evaluate(solution, inputs).values.item()

    # Update and save the parameters
    inputs["OCV entropic change [V.K-1]"] = pybop.Interpolant(
        init_soc, entropic_change, name="Entropic change"
    )
    for key in [
        "Cell thermal mass [J/K]",
        "Surface thermal mass [J/K]",
        "Cell heat transfer coefficient [W/K]",
        "Surface heat transfer coefficient [W/K]",
        "OCV entropic change [V.K-1]",
    ]:
        param.update({key: inputs[key]})
    param.update(
        {
            "Thermal noise variance [K]": inputs["Sigma for output 1"],
            "Thermal test temperature [K]": np.mean(init_temperature),
            "Mean thermal RMSE [K]": np.mean(rmse_K),
        }
    )
    with open(cell_path / f"params_{direction}.pickle", "wb") as file:
        pickle.dump(param, file)

    # Plot the entropic change versus stoichiometry
    fig, ax = plt.subplots(1, 1, figsize=(5, 3), dpi=300)
    ax.set_title(cell_type)
    soc = np.linspace(0, 1, 101)
    ax.plot(soc, inputs["OCV entropic change [V.K-1]"](soc) * 1e3)
    ax.scatter(init_soc, entropic_change * 1e3, marker="x")  # V to mV
    ax.set_xlabel("State of charge")
    ax.set_ylabel("OCV entropic change [mV.K-1]")

    fig.savefig(
        cell_path / f"{cell_label}_entropic_coefficient.{args.fig_format}",
        pil_kwargs={"compression": "tiff_lzw"},  # for tif format only
    )

if args.show_plots:
    plt.show()
plt.close()
