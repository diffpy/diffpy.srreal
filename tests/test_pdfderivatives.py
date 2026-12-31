"""Analytic PDF derivatives for real-space and Debye calculations."""

import copy
import pickle

import numpy as np
import pytest
from test_peakprofile import MySawTooth
from testutils import (
    _maxNormDiff,
    loadDiffPyStructure,
    loadObjCrystCrystal,
)

from diffpy.srreal.parallel import createParallelCalculator
from diffpy.srreal.pdfbaseline import PDFBaseline
from diffpy.srreal.pdfcalculator import DebyePDFCalculator, PDFCalculator
from diffpy.srreal.pdfenvelope import PDFEnvelope
from diffpy.srreal.peakwidthmodel import PeakWidthModel
from diffpy.srreal.structureadapter import createStructureAdapter

ENVELOPE_PARAMETERS = ("scale", "qdamp", "spdiameter")


def make_calculator(cls, structure=None):
    # rmax lies between neighbor shells, so a small change of the structure
    # moves no pair across it.
    if cls is DebyePDFCalculator:
        # A fixed r-range extension and no precision cutoff keep the Q grid
        # and the pairs the same in both finite-difference evaluations.
        settings = dict(rmin=1.34, maxextension=0.61, debyeprecision=0)
    else:
        # Negligible peak tails keep finite differences smooth.
        settings = dict(peakprecision=1e-16)
    calc = cls(rmax=8.731, delta2=1.2, qbroad=0.03, **settings)
    if structure is not None:
        calc.eval(structure)
    return calc


def assert_same_to_rounding(rows, expected):
    # The columns of a request share the sum over the pairs, so a row can
    # differ in rounding from the same row of another request.  A row that
    # symmetry makes zero holds only rounding, far below the largest row.
    rows, expected = np.asarray(rows), np.asarray(expected)
    scale = np.abs(expected).max(axis=-1, keepdims=True)
    scale = np.maximum(scale, 1e-6 * scale.max())
    assert np.all(np.abs(rows - expected) <= 1e-9 * scale)


@pytest.fixture(params=[PDFCalculator, DebyePDFCalculator])
def calc_cls(request):
    return request.param


@pytest.fixture
def structure():
    return loadDiffPyStructure("TiO2_rutile-fit.stru")


@pytest.fixture
def adapter(structure):
    return createStructureAdapter(structure)


@pytest.fixture
def calc(calc_cls, adapter):
    return make_calculator(calc_cls, adapter)


@pytest.fixture
def envelope_calc(calc):
    calc.addEnvelope("sphericalshape")
    calc.scale = 1.7
    calc.qdamp = 0.06
    calc.spdiameter = 12.0
    return calc


@pytest.fixture
def partial_structure(structure):
    structure.occupancy = [0.8, 0.7, 0.6, 0.0, 0.5, 0.9]
    return structure


def test_mixed_request(calc):
    params = ["delta2", ("x", 2), "a", ("delta2", -1), ("uiso", 2), ("x", 2)]
    rows = calc.getPDFDerivatives(parameters=iter(params))
    assert rows.shape == (len(params), len(calc.rgrid))
    assert rows.dtype == np.float64
    assert rows.flags.c_contiguous and rows.flags.owndata
    np.testing.assert_array_equal(rows[0], rows[3])
    np.testing.assert_array_equal(rows[1], rows[5])
    singles = [calc.getPDFDerivatives([param]) for param in params]
    assert all(single.shape == (1, len(calc.pdf)) for single in singles)
    assert_same_to_rounding(rows, np.concatenate(singles))


def test_mixed_envelope_and_pair_derivatives(envelope_calc):
    calc = envelope_calc
    params = [
        "scale",
        ("occupancy", 2),
        "delta2",
        "qdamp",
        ("x", 1),
        ("uiso", 2),
        ("spdiameter", -1),
        "a",
    ]
    rows = calc.getPDFDerivatives(params)
    singles = [calc.getPDFDerivatives([p])[0] for p in params]
    assert_same_to_rounding(rows, singles)


def test_mixed_shared_variables(calc):
    params = [
        "scale",
        {"a": 0.5, ("x", 2): -1, "scale": 2},
        ("x", 2),
        {},
        {"a": 1, "b": 1, "c": 1},
    ]
    rows = calc.getPDFDerivatives(params)
    assert rows.shape == (len(params), len(calc.rgrid))
    zero = np.zeros(len(calc.rgrid))
    expected = []
    for param in params:
        terms = param.items() if isinstance(param, dict) else [(param, 1)]
        singles = (f * calc.getPDFDerivatives([key])[0] for key, f in terms)
        expected.append(sum(singles, zero))
    assert_same_to_rounding(rows, expected)
    assert not rows[3].any()


def test_unit_factor(calc):
    param = ("uiso", 2)
    plain = calc.getPDFDerivatives([param])
    assert np.array_equal(calc.getPDFDerivatives([{param: 1}]), plain)


def test_empty_request(calc):
    rows = calc.getPDFDerivatives([])
    assert rows.shape == (0, len(calc.rgrid))
    assert rows.dtype == np.float64
    assert rows.flags.c_contiguous and rows.flags.owndata


def test_empty_grid(calc):
    calc.rmin = calc.rmax
    calc.eval()
    assert calc.getPDFDerivatives(["delta2", "a"]).shape == (2, 0)
    assert calc.getPDFDerivatives([]).shape == (0, 0)


def check_central_difference(row, pdf_at, step):
    reference = (pdf_at(step) - pdf_at(-step)) / (2 * step)
    assert np.any(reference)
    assert _maxNormDiff(reference, row) <= 1e-7


def pdf_for_structure(calc, shifted):
    return make_calculator(type(calc), shifted).pdf


@pytest.mark.parametrize("name", ENVELOPE_PARAMETERS)
def test_envelope_derivative(envelope_calc, name):
    calc = envelope_calc
    value = getattr(calc, name)

    def pdf_at(shift):
        setattr(calc, name, value + shift)
        return calc.pdf

    assert calc.hasPDFDerivative(name)
    check_central_difference(calc.getPDFDerivatives([name])[0], pdf_at, 1e-5)


@pytest.mark.parametrize("site", [0, 2, 3])  # Ti, O, vacant O
def test_occupancy_derivative(calc_cls, partial_structure, site):
    calc = make_calculator(calc_cls, partial_structure)
    if calc_cls is PDFCalculator:
        assert calc.baseline.type() == "linear"

    def pdf_at(shift):
        shifted = partial_structure.copy()
        shifted[site].occupancy += shift
        return pdf_for_structure(calc, shifted)

    assert calc.hasPDFDerivative("occupancy", site)
    row = calc.getPDFDerivatives([("occupancy", site)])[0]
    check_central_difference(row, pdf_at, 1e-5)


@pytest.mark.parametrize("name,step", [("delta2", 5e-5), ("qbroad", 1.5e-6)])
def test_peak_width_derivative(calc, adapter, name, step):
    def pdf_at(shift):
        other = make_calculator(type(calc))
        setattr(other, name, getattr(calc, name) + shift)
        other.eval(adapter)
        return other.pdf

    assert calc.hasPDFDerivative(name)
    check_central_difference(calc.getPDFDerivatives([name])[0], pdf_at, step)


def test_uiso_derivative(calc, adapter):
    def pdf_at(shift):
        shifted = adapter.clone()
        shifted[2].uij_cartn += shift * np.eye(3)
        return pdf_for_structure(calc, shifted)

    assert calc.hasPDFDerivative("uiso", 2)
    row = calc.getPDFDerivatives([("uiso", 2)])[0]
    check_central_difference(row, pdf_at, 2e-7)


def test_shared_uiso_derivative(calc, adapter):
    def pdf_at(shift):
        shifted = adapter.clone()
        for atom in shifted:
            atom.uij_cartn += shift * np.eye(3)
        return pdf_for_structure(calc, shifted)

    shared = {("uiso", i): 1 for i in range(len(adapter))}
    row = calc.getPDFDerivatives([shared])[0]
    check_central_difference(row, pdf_at, 2e-7)


@pytest.mark.parametrize("direct,site", [(False, 2), (True, 3)])
def test_x_derivative_and_site_index(
    calc_cls, structure, adapter, direct, site
):
    calc = make_calculator(calc_cls, structure if direct else adapter)
    np.testing.assert_allclose(
        adapter[site].xyz_cartn, structure[site].xyz_cartn
    )

    def pdf_at(shift):
        shifted = adapter.clone()
        shifted[site].xyz_cartn[0] += shift
        return pdf_for_structure(calc, shifted)

    assert calc.hasPDFDerivative(name="x", site=site)
    row = calc.getPDFDerivatives([("x", site)])[0]
    check_central_difference(row, pdf_at, 3e-6)


def test_lattice_derivative(calc, adapter):
    def pdf_at(shift):
        shifted = adapter.clone()
        a, *rest = shifted.getLatPar()
        shifted.setLatPar(a + shift, *rest)
        # Rutile has perpendicular axes, so scaling x alone keeps the
        # fractional coordinates fixed.
        for atom in shifted:
            atom.xyz_cartn[0] *= (a + shift) / a
        return pdf_for_structure(calc, shifted)

    assert calc.hasPDFDerivative("a")
    check_central_difference(calc.getPDFDerivatives(["a"])[0], pdf_at, 3e-6)


def assert_unavailable(calc, name, reason, site=-1):
    assert calc.hasPDFDerivative(name, site) is False
    with pytest.raises(ValueError) as exc:
        calc.getPDFDerivatives([(name, site)])
    assert f"PDF derivative '{name}'" in str(exc.value)
    assert reason in str(exc.value)


def check_envelopes_without_pair_derivatives(calc):
    assert not calc.hasPDFDerivative("delta2")
    for name in ENVELOPE_PARAMETERS:
        assert calc.hasPDFDerivative(name)
        assert calc.getPDFDerivatives([name]).shape == (1, len(calc.rgrid))


def test_envelopes_before_eval(calc_cls):
    calc = make_calculator(calc_cls)
    calc.addEnvelope("sphericalshape")
    check_envelopes_without_pair_derivatives(calc)


def test_shared_envelopes_before_eval(calc_cls):
    calc = make_calculator(calc_cls)
    rows = calc.getPDFDerivatives([{"scale": 1, "qdamp": -2}])
    assert rows.shape == (1, len(calc.rgrid))


def test_envelopes_parallel(envelope_calc, adapter):
    parallel = createParallelCalculator(envelope_calc, 2, map)
    parallel.eval(adapter)
    check_envelopes_without_pair_derivatives(parallel)


def test_envelopes_after_pickle(envelope_calc):
    expected = envelope_calc.getPDFDerivatives(ENVELOPE_PARAMETERS)
    restored = pickle.loads(pickle.dumps(envelope_calc))
    check_envelopes_without_pair_derivatives(restored)
    np.testing.assert_array_equal(
        restored.getPDFDerivatives(ENVELOPE_PARAMETERS), expected
    )


def test_removed_envelopes(envelope_calc):
    calc = envelope_calc
    calc.popEnvelope("qresolution")
    assert_unavailable(calc, "qdamp", "no such envelope in use")
    assert calc.hasPDFDerivative("scale")
    calc.clearEnvelopes()
    for name in ENVELOPE_PARAMETERS:
        assert_unavailable(calc, name, "no such envelope in use")


def test_custom_scale_envelope(calc):
    class CustomScale(PDFEnvelope):
        def type(self):
            return "scale"

        def __call__(self, r):
            return 2.0

    calc.addEnvelope(CustomScale())
    assert_unavailable(calc, "scale", "unsupported custom envelope")


def test_before_eval(calc_cls):
    calc = make_calculator(calc_cls)
    assert_unavailable(calc, "delta2", "eval()")
    assert calc.getPDFDerivatives([]).shape == (0, len(calc.rgrid))


def test_invalid_parameters(calc, adapter):
    assert_unavailable(calc, "unknown", "unknown PDF parameter")
    assert_unavailable(calc, "x", "site index out of range", len(adapter))
    assert_unavailable(calc, "x", "site index out of range")
    assert_unavailable(calc, "delta2", "take no site index", 0)
    with pytest.raises(ValueError, match="unknown PDF parameter"):
        calc.getPDFDerivatives(["delta2", "unknown"])


def test_changed_attribute(calc):
    calc.delta2 += 0.1
    assert_unavailable(calc, "delta2", "eval()")
    calc.eval()
    assert calc.hasPDFDerivative("delta2")


def test_in_place_change(calc, adapter):
    adapter[2].xyz_cartn[0] += 0.1
    assert_unavailable(calc, "x", "eval()", 2)
    calc.eval()
    assert calc.hasPDFDerivative("x", 2)


def test_changed_evaluator(calc):
    calc.evaluatortype = "BASIC"
    assert_unavailable(calc, "delta2", "eval()")
    calc.eval()
    assert calc.hasPDFDerivative("delta2")


def test_changed_partition(calc):
    calc._setupParallelRun(0, 2)
    calc.eval()
    assert_unavailable(calc, "delta2", "partitioned parallel evaluation")
    calc._setupParallelRun(0, 1)
    assert_unavailable(calc, "delta2", "eval()")
    calc.eval()
    assert calc.hasPDFDerivative("delta2")


def test_parallel_calculation(calc, adapter):
    parallel = createParallelCalculator(calc, 2, map)
    parallel.eval(adapter)
    assert_unavailable(parallel, "delta2", "eval()")


def test_python_width_model(calc_cls, adapter):
    class FixedWidth(PeakWidthModel):
        def calculate(self, bonds):
            return 0.2

        def maxWidth(self, structure, rmin, rmax):
            return 0.2

    calc = calc_cls(peakwidthmodel=FixedWidth())
    calc.eval(adapter)
    assert_unavailable(calc, "x", "unsupported peak width model", 2)


def test_python_profile(adapter):
    calc = PDFCalculator(peakprofile=MySawTooth())
    calc.eval(adapter)
    assert_unavailable(calc, "delta2", "unsupported peak profile")


def test_pyobjcryst_crystal(calc_cls, has_pyobjcryst, _msg_nopyobjcryst):
    if not has_pyobjcryst:
        pytest.skip(_msg_nopyobjcryst)
    calc = make_calculator(calc_cls)
    calc.eval(loadObjCrystCrystal("TiO2_rutile-fit.cif"))
    assert_unavailable(calc, "x", "symmetry expansion", 0)
    assert_unavailable(calc, "a", "require isotropic sites")
    assert calc.hasPDFDerivative("uiso", 0)
    assert calc.hasPDFDerivative("delta2")
    rows = calc.getPDFDerivatives(["delta2", ("uiso", 0)])
    assert rows.shape == (2, len(calc.rgrid))


def test_python_envelope(calc):
    class Ramp(PDFEnvelope):
        def type(self):
            return "ramp"

        def __call__(self, r):
            return 1 + 0.1 * r

    params = ["delta2", ("x", 2)]
    original = calc.getPDFDerivatives(params)
    ramp = Ramp()
    calc.addEnvelope(ramp)
    calc.eval()
    expected = original * ramp(calc.rgrid)
    np.testing.assert_allclose(calc.getPDFDerivatives(params), expected)


def test_python_linear_baseline(adapter):
    class CustomLinear(PDFBaseline):
        def __init__(self):
            super().__init__()
            self.slope = 0.0
            self._registerDoubleAttribute("slope")

        def type(self):
            return "linear"

        def __call__(self, r):
            return self.slope * r

    calc = make_calculator(PDFCalculator, adapter)
    params = ["delta2", ("x", 2)]
    expected = calc.getPDFDerivatives(params)
    calc.baseline = CustomLinear()
    calc.eval()
    for name in ("a", "b", "c", "alpha", "beta", "gamma"):
        assert_unavailable(calc, name, "custom linear baseline")
    assert calc.hasPDFDerivative("delta2")
    assert calc.hasPDFDerivative("x", 2)
    np.testing.assert_array_equal(calc.getPDFDerivatives(params), expected)


def test_derivatives_preserve_calculation(calc):
    pdf, value, evaluator = calc.pdf, calc.value, calc.evaluatortypeused
    calc.getPDFDerivatives(["delta2", ("x", 2), "a"])
    np.testing.assert_array_equal(calc.pdf, pdf)
    np.testing.assert_array_equal(calc.value, value)
    assert calc.evaluatortypeused == evaluator


@pytest.mark.parametrize("method", ["pickle", "copy"])
def test_restored_calculator(calc, method):
    original = calc.getPDFDerivatives(["delta2"])
    if method == "pickle":
        restored = pickle.loads(pickle.dumps(calc))
    else:
        restored = copy.copy(calc)
    assert_unavailable(restored, "delta2", "eval()")
    restored.eval()
    assert restored.hasPDFDerivative("delta2")
    np.testing.assert_array_equal(
        restored.getPDFDerivatives(["delta2"]), original
    )


@pytest.mark.parametrize(
    "item", [1, None, ("x",), ("x", 1, 2), (1, 0), ("x", 0.5), ("x", "0")]
)
def test_invalid_item(calc, item):
    message = r"name string or a \(name, site\) pair"
    with pytest.raises(TypeError, match=message):
        calc.getPDFDerivatives(["delta2", item])


def test_unavailable_shared_parameter(calc_cls):
    calc = make_calculator(calc_cls)
    with pytest.raises(ValueError) as single:
        calc.getPDFDerivatives(["delta2"])
    with pytest.raises(ValueError) as shared:
        calc.getPDFDerivatives([{"scale": 1, "delta2": 1}])
    assert str(shared.value) == str(single.value)


@pytest.mark.parametrize("key", [1, ("x", "0")])
def test_invalid_parameter_key(calc, key):
    message = r"name string or a \(name, site\) pair"
    with pytest.raises(TypeError, match=message):
        calc.getPDFDerivatives([{key: 1}])


@pytest.mark.parametrize("factor", ["1", np.complex64(1j)])
def test_invalid_parameter_factor(calc, factor):
    with pytest.raises(TypeError, match="real number"):
        calc.getPDFDerivatives([{"scale": factor}])


def test_zero_displacement(calc_cls, adapter):
    adapter[2].uij_cartn = np.zeros((3, 3))
    calc = make_calculator(calc_cls, adapter)
    assert_unavailable(calc, "uiso", "site displacement is not positive", 2)


def test_debye_changed_rstep(adapter):
    calc = make_calculator(DebyePDFCalculator, adapter)
    original_size = len(calc.rgrid)
    calc.rstep = 0.0104
    assert len(calc.rgrid) != original_size
    assert calc.hasPDFDerivative("delta2")
    assert calc.getPDFDerivatives(["delta2"]).shape == (1, len(calc.rgrid))
