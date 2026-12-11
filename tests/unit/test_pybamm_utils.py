import sys
from pathlib import Path

import pybamm
import pytest

import pybop

PROCEDURE_DIR = Path("examples") / "scripts/synthetic_data/procedures"


class TestParameterUtils:
    """
    A class to test parameter sets.
    """

    pytestmark = pytest.mark.unit

    def test_set_formation_concentrations(self):
        parameter_values = pybamm.ParameterValues("Chen2020")
        pybop.pybamm.set_formation_concentrations(parameter_values)

        InitialCn = "Initial concentration in negative electrode [mol.m-3]"
        InitialCp = "Initial concentration in positive electrode [mol.m-3]"

        parameter_values.set_initial_state(0.5)
        cn_half = parameter_values[InitialCn]
        cp_half = parameter_values[InitialCp]

        parameter_values.set_initial_state(1.0)
        assert parameter_values[InitialCn] > cn_half
        assert parameter_values[InitialCp] < cp_half

        parameter_values.set_initial_state(0.0)
        assert parameter_values[InitialCn] < cn_half
        assert parameter_values[InitialCp] > cp_half


@pytest.mark.skipif(
    sys.version_info >= (3, 13), reason="requires a python version < 3.13"
)
class TestSyntheticUtils:
    """
    A class to test the synthetic generation procedure.
    """

    pytestmark = pytest.mark.unit

    def test_simulate_procedure(self, tmp_path):
        import pyprobe

        model = pybamm.lithium_ion.SPM()
        full_cell_parameters = pybamm.ParameterValues("Chen2020")
        cell_info = {
            "Cell type": "LG M50 Synthetic",
            "Cell format": "full cell",
        }
        procedures = [
            "Capacity determination.json",
            "pOCV.json",
            "GITT.json",
            "EIS charge.json",
            "Rate capability.json",
            "Validation pulses discharge.json",
            "Validation pulses charge.json",
        ]
        cell = pybop.pybamm.simulate_procedure(
            info=cell_info,
            model=model,
            parameter_values=full_cell_parameters,
            spec_path=[PROCEDURE_DIR / p for p in procedures],
        )
        assert isinstance(cell, pyprobe.Cell)

        # Test export
        pybop.pybamm.archive_data(cell=cell, archive_root=tmp_path)

    def test_convert_to_half_cell_parameters(self):
        import pyprobe

        model_options = {
            "working electrode": "positive"
        }  # PyBaMM uses "positive" for all half-cells
        half_cell_model = pybamm.lithium_ion.SPM(model_options)
        full_cell_parameters = pybamm.ParameterValues("Chen2020")

        for electrode, Vmin, Vmax in zip(
            ["negative", "positive"], [0.05, 3.5], [1.5, 4.4], strict=False
        ):
            half_cell_parameters = pybop.pybamm.convert_to_half_cell_parameters(
                full_cell_parameters, electrode
            )
            half_cell_parameters.update(
                {"Lower voltage cut-off [V]": Vmin, "Upper voltage cut-off [V]": Vmax}
            )
            cell_info = {
                "Cell type": "LG M50 Synthetic",
                "Cell format": f"{electrode} half cell",
            }
            cell = pybop.pybamm.simulate_procedure(
                info=cell_info,
                model=half_cell_model,
                parameter_values=half_cell_parameters,
                spec_path=PROCEDURE_DIR / f"pOCP {electrode}.json",
            )
            assert isinstance(cell, pyprobe.Cell)

    def test_input_validation(self):
        model = pybamm.lithium_ion.SPM()
        full_cell_parameters = pybamm.ParameterValues("Chen2020")

        cell_info = {
            "Cell type": "LG M50 Synthetic",
            "Cell format": "unknown",
        }
        with pytest.raises(ValueError, match="Unsupported cell type"):
            pybop.pybamm.simulate_procedure(
                info=cell_info,
                model=model,
                parameter_values=full_cell_parameters,
                spec_path=PROCEDURE_DIR / "pOCV.json",
            )

        cell_info = {
            "Cell type": "LG M50 Synthetic",
            "Cell format": "half cell negative",
        }
        full_cell_parameters.pop("Negative electrode OCP [V]")
        with pytest.raises(KeyError, match="source parameter was not found"):
            pybop.pybamm.convert_to_half_cell_parameters(
                full_cell_parameters, "negative"
            )

    def test_flatten_sequence(self):
        sequence = [
            ("step 1",),
            ("step 2a", "step 2b"),
            ("step 3a", "step 3b"),
        ]
        flat_sequence = pybop.pybamm.synthetic_utils._flatten_sequence(
            sequence, delete_indices=[1]
        )
        assert flat_sequence == [
            "step 1",
            "step 2b",
            "step 3a",
            "step 3b",
        ]
        flat_sequence = pybop.pybamm.synthetic_utils._flatten_sequence(sequence)
        assert flat_sequence == [
            "step 1",
            "step 2a",
            "step 2b",
            "step 3a",
            "step 3b",
        ]
