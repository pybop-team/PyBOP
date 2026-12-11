import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pybamm
import pyprobe
import scienceplots  # noqa: F401
from matplotlib import colormaps

import pybop
from pybop.applications.utils import (
    downsample,
    filter_with_preceding_row,
    get_cells,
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

The full-cell EIS procedure is 9 cycles of the following steps:
0. Charge at C/10 for 1 hour or until 4.2 V
1. Rest for 4 hours
2. Potentiostatic EIS with 0.0042 V amplitude

Our rate capability procedure is:
For each rate in [C/10, C/5, C/ 3, C/2, 1C]
0. Discharge at {rate} until Vmin
1. Rest for 1 hour
2. Charge at {rate} until Vmax
3. Hold at Vmax until C/20
4. Rest for 1 hour

For each full-cell, estimate the electrolyte parameters by fitting the highest
-rate charge and discharge jointly with EIS spectra measured at different SOC.
"""

parser = argparse.ArgumentParser()
parser.add_argument("--draft", action="store_true", help="Draft mode")
parser.add_argument("--show-plots", action="store_true", help="Show plots")
parser.add_argument("--fig-format", type=str, default="png", help="Figure format")
args = parser.parse_args()

plt.style.use("science")
colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

if args.draft:
    plt.rcParams.update({"text.usetex": False})
    maxiter = 5
else:
    maxiter = 250

# Set up model
model_options = {"surface form": "negative differential"}
model = pybop.lithium_ion.GroupedDFN(name="DFN", options=model_options)
x_variable = "Discharge capacity [A.h]"  # "Time [s]"
output_variables = ["Time [s]", "Voltage [V]", "Discharge capacity [A.h]"]

# Options
OCP_type = "pOCP"
DIRECTIONS = ["charge", "discharge"]


def create_eis_problems(cell_path, direction, fitting_parameters):
    """Load and plot the EIS data and set up the corresponding fitting problems."""
    other_direction = "discharge" if direction == "charge" else "charge"

    # Load the extra parameters and then update with the desired direction
    with open(cell_path / f"params_{other_direction}.pickle", "rb") as file:
        other_param = pickle.load(file)
    model_param = pybamm.ParameterValues(other_param.copy())
    with open(cell_path / f"params_{direction}.pickle", "rb") as file:
        param = pickle.load(file)
    model_param.update(pybamm.ParameterValues(param))

    # Use the model's initial state function
    model_param._set_initial_state = model.set_initial_state  # noqa: SLF001

    # Get data
    eis_cell = pyprobe.load_archive(
        str(cell.info["Archive"] / (cell.info["Associated"]["Full-cell EIS"]))
    )
    experiment = eis_cell.procedure["EIS charge"].experiment("EIS charge")

    # Fit the DC voltages to the OCV function to obtain SOC, assume evenly spaced
    # but allow a small voltage offset between initial (rest) voltage and OCV
    voltage_points = (
        experiment.lf.select("Initial voltage [V]")
        .drop_nulls()
        .unique(maintain_order=True)
        .collect()
        .to_numpy()
        .flatten()
    )
    N_SOC = len(voltage_points)
    naive_soc = 0.1 + 0.1 * np.arange(N_SOC)
    _, SOC_vec, _ = shift_ocv_to(voltage_points, param, naive_soc, OCP_type)

    # Set up Nyquist plot
    fig, ax = plt.subplots(1, 1, figsize=(4.05, 3), dpi=300)
    ax.set_title(f"{cell_type}, Nyquist plot")
    ax.set_xlabel(r"Re(Z) [m$\Omega$]")
    ax.set_ylabel(r"-Im(Z) [m$\Omega$]")
    ax.yaxis.set_label_coords(-0.08, 0.5)
    colourmap = colormaps["viridis"].resampled(N_SOC)

    # Update the parameters
    model_param.update(fitting_parameters)

    # Find the frequency range for each SOC point
    idx_fmin = []
    for i in range(N_SOC):
        eis_data = experiment.cycle(i).step(2)
        frequencies = eis_data.get("Frequency [Hz]")
        Zr = eis_data.get("Impedance (real) [Ohm]")
        Zj = eis_data.get("Impedance (imag) [Ohm]")

        # Limit the frequency range to the <45 degree portion of the diffusion tail
        R0 = model_param["Series resistance (ECM) [Ohm]"]
        Rct = model_param["Charge transfer resistance [Ohm]"].y[i]
        f_Rct = np.where(Zr < R0 + Rct)[0]
        gradient = np.diff(-Zj) / np.diff(Zr)
        idx_fmin.append(np.maximum(f_Rct[-1] + 15, np.where(gradient < 1)[0][-1] + 1))
    idx_fmin = np.max(idx_fmin)

    # Estimate electrolyte parameters jointly from all SOC points
    problems = []
    params = []
    for i in range(N_SOC):
        eis_data = experiment.cycle(i).step(2)
        frequencies = eis_data.get("Frequency [Hz]")
        Zr = eis_data.get("Impedance (real) [Ohm]")
        Zj = eis_data.get("Impedance (imag) [Ohm]")

        Z = Zr + 1j * Zj  # impedance data [Ohm]
        Z = np.asarray(Z, dtype=np.complex128)

        # Add to plot, include a few points outside of the fitting region
        label = rf"{(100 * SOC_vec[i]):.0f} \%"
        Z_plot = Z[: idx_fmin + 2]
        ax.scatter(
            Z_plot.real * 1e3,
            -Z_plot.imag * 1e3,
            color=colourmap(i / N_SOC),
            marker=".",
            s=4,
            alpha=0.8,
            label=f"_{label}",
        )

        # Select range for fitting
        dataset = pybop.Dataset(
            {
                "Frequency [Hz]": frequencies[:idx_fmin],
                "Impedance [Ohm]": Z[:idx_fmin],
            },
            domain="Frequency [Hz]",
        )

        # Set state of charge
        param_i = model_param.copy()
        param_i.set_initial_state(SOC_vec[i])

        # Set up an optimisation problem
        simulator = pybop.pybamm.EISSimulator(
            model.new_copy(), parameter_values=param_i, f_eval=dataset["Frequency [Hz]"]
        )
        cost = pybop.RootMeanSquaredError(dataset, target="Impedance [Ohm]")
        problems.append(pybop.Problem(simulator=simulator, cost=cost))
        params.append(param_i)

    return problems, experiment, SOC_vec, idx_fmin, params, fig, ax


def create_rate_problems(cell_path, direction, fitting_parameters, ax):
    """Load and plot the rate capability data and set up the corresponding fitting problems."""
    other_direction = "discharge" if direction == "charge" else "charge"

    # Load the extra parameters and then update with the desired direction
    with open(cell_path / f"params_{other_direction}.pickle", "rb") as file:
        other_param = pickle.load(file)
    model_param = pybamm.ParameterValues(other_param.copy())
    with open(cell_path / f"params_{direction}.pickle", "rb") as file:
        param = pickle.load(file)
    model_param.update(pybamm.ParameterValues(param))

    # Use the model's initial state function
    model_param._set_initial_state = model.set_initial_state  # noqa: SLF001

    # Update the parameters
    model_param.update(fitting_parameters)

    # Iterate over each rate
    procedure = cell.procedure["Rate capability"]
    rates = ["C/10", "C/5", "C/3", "C/2", "1C"]
    problems = []
    for i, rate in enumerate(rates):
        # In the BP2 experiments, step 9 was mistakenly skipped so we need to shift the step numbers
        shift = 1 if cell_type in ["LithiumWerks M1B", "Molicel P45B"] and i > 1 else 0

        if direction == "discharge":
            steps = range(i * 5 - shift, i * 5 - shift + 2)
        else:
            shift2 = (
                1 if cell_type in ["LithiumWerks M1B", "Molicel P45B"] and i > 0 else 0
            )
            steps = range(i * 5 - shift + 2, i * 5 - shift2 + 5)
        dataset = pybop.import_pyprobe_result(
            filter_with_preceding_row(
                procedure, experiment="Rate capability", step=steps
            )
        )
        initial_capacity = dataset["Discharge capacity [A.h]"][0]
        dataset["Discharge capacity [A.h]"] = (
            dataset["Discharge capacity [A.h]"] - initial_capacity
        )
        x_data = dataset[x_variable] - np.min(dataset[x_variable])
        x, y = downsample(x_data, dataset["Voltage [V]"], tol_x=np.max(x_data) / 200)
        label = rate if direction == "discharge" else "_rate"
        ax.scatter(x, y, marker=".", s=4, color=colours[i], label=label)

        # Define protocol
        model_param.set_initial_state(f"{dataset['Voltage [V]'][-1]} V")  # final state
        model_param["Initial SoC"] += (
            dataset["Discharge capacity [A.h]"][-1]
            / model_param["Measured cell capacity [A.h]"]
        )
        if direction == "discharge":
            model_param["Initial SoC"] = np.minimum(1.0, model_param["Initial SoC"])
        input_data = pybop.generate_consistent_current(dataset, tolerance=1e-3)
        input_data = pybop.downsample_constant_current(
            input_data, tolerance=model_param["Nominal cell capacity [A.h]"] / 100
        )
        print(f"Downsampled {len(dataset)} to {len(input_data)} points")
        model_param["Current function [A]"] = pybop.Interpolant(
            input_data["Time [s]"], input_data["Current [A]"], name="Current function"
        )

        # Define the optimisation problem
        simulator = pybop.pybamm.Simulator(
            model,
            parameter_values=model_param,
            protocol=(input_data["Time [s]"], dataset["Time [s]"]),
        )
        cost = pybop.RootMeanSquaredError(
            dataset, target="Voltage [V]", weighting="domain"
        )
        problems.append(pybop.Problem(simulator=simulator, cost=cost))

    return problems


for cell in get_cells():
    cell_label = cell.info["Cell label"]
    cell_type = cell.info["Cell type"]
    cell_path = Path(__file__).parent / "results" / cell_type / cell_label

    """ Create and then jointly optimise the frequency- and time-domain problems. """
    eis_direction = "charge"

    with open(cell_path / f"params_{eis_direction}.pickle", "rb") as file:
        param = pickle.load(file)
    model_param = pybamm.ParameterValues(param)

    # Define the shared parameters
    fitting_parameters = {
        "Reference electrolyte capacity [A.h]": pybop.Parameter(
            initial_value=0.2, bounds=[5e-3, 0.5]
        ),
        "Electrolyte diffusion time scale [s]": pybop.Parameter(
            initial_value=200,
            distribution=pybop.LogUniform(1, 1e3),
            transformation=pybop.LogTransformation(),
        ),
        "Positive electrode relative porosity": pybop.Parameter(
            initial_value=0.7, bounds=[0.4, 1]
        ),
        "Negative electrode relative porosity": pybop.Parameter(
            initial_value=0.7, bounds=[0.4, 1]
        ),
        "Positive electrode relative transport efficiency": pybop.Parameter(
            initial_value=0.5, bounds=[0.1, 0.9]
        ),
        "Negative electrode relative transport efficiency": pybop.Parameter(
            initial_value=0.5, bounds=[0.1, 0.9]
        ),
        "Cation transference number": pybop.Parameter(
            initial_value=0.3, bounds=[0.1, 0.5]
        ),
        "Thermodynamic factor": pybop.Parameter(initial_value=1.0, bounds=[0.9, 3.0]),
        "Series resistance [Ohm]": pybop.Parameter(
            initial_value=model_param["Series resistance (ECM) [Ohm]"], bounds=[0, 0.1]
        ),
    }
    if isinstance(model, pybop.lithium_ion.GroupedDFN):
        fitting_parameters["Reference electrolyte conductance [S]"] = pybop.Parameter(
            initial_value=200, bounds=[1e2, 1e3]
        )

    # Prepare to plot the rate capability data
    rate_fig, rate_ax = plt.subplots(1, 1, figsize=(5, 3), dpi=300)
    rate_ax.set_xlabel(x_variable.replace("capacity [A.h]", "throughput [A.h]"))
    rate_ax.set_ylabel("Voltage [V]")
    rate_ax.yaxis.set_label_coords(-0.08, 0.5)

    # Create the problems to optimise
    eis_problems, eis_experiment, SOC_vec, idx_fmin, params, fig, ax = (
        create_eis_problems(cell_path, eis_direction, fitting_parameters)
    )
    charge_problems = create_rate_problems(
        cell_path, "charge", fitting_parameters, rate_ax
    )
    discharge_problems = create_rate_problems(
        cell_path, "discharge", fitting_parameters, rate_ax
    )

    # Provide cell-specific initial values
    if cell_type == "LithiumWerks M1B":
        initial_values = [  # C08
            1.56111605e-01,
            2.11925161e02,
            6.23441526e-01,
            4.52485959e-01,
            8.91747386e-01,
            2.99528132e-01,
            1.52194881e-01,
            2.77307094e00,
            3.92233647e-02,
            9.69519343e02,
        ]
    elif cell_type == "Molicel P45B":
        initial_values = [  # C07
            3.68926130e-01,
            6.01019607e00,
            4.18882909e-01,
            9.79695569e-01,
            4.60910559e-01,
            6.03174277e-01,
            1.33051479e-01,
            1.73905392e00,
            6.49906331e-03,
            9.55164521e02,
        ]
    elif cell_type == "LG M50 Synthetic":
        initial_values = [
            2.26552651e-01,
            1.39441309e02,
            9.08568294e-01,
            9.54362337e-01,
            8.76751080e-01,
            2.84800981e-01,
            2.67605860e-01,
            1.52841142e00,
            2.91958927e-03,
            1.95392767e02,
        ]
    elif cell_type == "Enertech SPB655060 Synthetic":
        initial_values = [
            1.74984554e-01,
            1.66830753e02,
            7.00418585e-01,
            7.80238231e-01,
            3.44351401e-01,
            1.56799000e-01,
            1.07275594e-01,
            1.27928829e00,
            8.39473863e-04,
            1.93577046e02,
        ]
    else:
        initial_values = None

    meta_problem = pybop.MetaProblem(
        *eis_problems,
        *charge_problems[-1:],
        *discharge_problems[-1:],
        weights=np.ones(11) * 1e3,  # convert Ohm to mOhm and V to mV
    )
    if initial_values is not None:
        meta_problem.parameters.update(
            initial_values=initial_values[: len(fitting_parameters.keys())]
        )
    options = pybop.SciPyMinimizeOptions(method="trust-constr", maxiter=maxiter)
    optim = pybop.SciPyMinimize(meta_problem, options=options)
    result = optim.run()
    print(result)
    inputs = result.best_inputs

    """ Compare frequency-domain predictions to the EIS data. """
    N_SOC = len(params)
    rmse_mOhm = np.zeros(N_SOC)
    colourmap = colormaps["viridis"].resampled(N_SOC)
    for i, problem in enumerate(eis_problems):
        solution = problem.simulate(inputs=inputs)
        Z = problem.target_data["Impedance [Ohm]"]

        # Add simluation to plot
        label = rf"{(100 * SOC_vec[i]):.0f} \%"
        ax.plot(
            solution["Impedance [Ohm]"].data.real * 1e3,
            -solution["Impedance [Ohm]"].data.imag * 1e3,
            color=colourmap(i / N_SOC),
            alpha=0.8,
            linewidth=1,
            label=label,
        )
        ax.scatter(
            Z[[0, -1]].real * 1e3,
            -Z[[0, -1]].imag * 1e3,
            color=colourmap(i / N_SOC),
            marker="*",
            s=8,
            alpha=0.8,
            edgecolors="red",
            linewidth=0.5,
            label=f"_{label}",
        )

        rmse_mOhm[i] = problem.cost.evaluate(solution, inputs).values.item() * 1e3

    rmse = {"Mean EIS RMSE [mOhm]": np.mean(rmse_mOhm)}
    print("Mean EIS RMSE [mOhm]:", rmse["Mean EIS RMSE [mOhm]"])

    ax.legend(fontsize="small", loc="center left", bbox_to_anchor=(1, 0.5))
    ax.axhline(color="k", linewidth=0.5)
    ax.grid(True)
    ax.axis("equal")

    """ Compare time-domain predictions to the rate capability data. """
    sum_squared_error_mV2 = {direction: 0 for direction in DIRECTIONS}
    domain_length = {direction: 0 for direction in DIRECTIONS}
    for direction, rate_problems in zip(
        DIRECTIONS,
        [charge_problems, discharge_problems],
        strict=False,
    ):
        for i, problem in enumerate(rate_problems):
            problem.simulator.set_output_variables(output_variables)
            solution = problem.simulate(inputs=inputs)
            x_data = solution[x_variable].data - np.min(solution[x_variable].data)
            x, y = downsample(
                x_data, solution["Voltage [V]"].data, tol_x=np.max(x_data) / 200
            )
            label = "_rate" if (direction == "charge" or i < 4) else "Simulation"
            rate_ax.plot(x, y, ls="--", linewidth=1, color="black", label=label)

            # Evaluate the error
            rmse_mV = problem.cost.evaluate(solution).values.item() * 1e3
            sum_squared_error_mV2[direction] += rmse_mV**2 * len(problem.domain_data)
            domain_length[direction] += len(problem.domain_data)

        # Average error over all rates
        rmse[f"Mean {direction} RMSE [mV]"] = np.sqrt(
            sum_squared_error_mV2[direction] / domain_length[direction]
        )
        print(f"Mean {direction} RMSE [mV]:", rmse[f"Mean {direction} RMSE [mV]"])

    rate_ax.set_title(cell_type)
    rate_ax.legend()

    # Update and save parameters
    model_param.update(inputs)
    fitting_parameters.update(inputs)
    for key in fitting_parameters.keys():
        value = model_param.evaluate(fitting_parameters[key])
        model_param.update({key: value})
        param.update({key: value})
    param.update(rmse)
    with open(cell_path / f"params_{eis_direction}.pickle", "wb") as file:
        pickle.dump(param, file)

    rate_fig.savefig(
        cell_path / f"{cell_label}_{model.name}_rates.{args.fig_format}",
        pil_kwargs={"compression": "tiff_lzw"},  # for tif format only
    )
    fig.savefig(
        cell_path / f"{cell_label}_EIS_electrolyte.{args.fig_format}",
        pil_kwargs={"compression": "tiff_lzw"},  # for tif format only
    )

if args.show_plots:
    plt.show()
plt.close()
