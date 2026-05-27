"""Tests for Solid Mechanics — Euler buckling and insertion evaluation."""

from src.physics.mechanics import (
    ArrayGeometry,
    InsertionResult,
    Material,
    ProbeDesign,
)


class TestProbeDesign:
    """Test probe design calculations."""

    def test_short_probe_succeeds_3d(self) -> None:
        """3mm PVAc-CNC probe should survive 3D array insertion."""
        probe = ProbeDesign(
            material=Material.PVAC_CNC,
            length=3e-3,
            width=140e-6,
            thickness=40e-6,
            geometry=ArrayGeometry.ARRAY_3D,
            safety_factor=2.0,
        )
        result = probe.evaluate_insertion()
        assert result.regime == "success"
        assert result.margin >= 1.0

    def test_longer_probe_has_lower_margin(self) -> None:
        """5.5mm probe has lower margin than 3mm probe (same material)."""
        # Same material, different lengths — longer = lower margin
        short = ProbeDesign(
            material=Material.PVAC_CNC,
            length=3e-3,
            width=140e-6,
            thickness=40e-6,
            geometry=ArrayGeometry.ARRAY_3D,
            safety_factor=2.0,
        )
        long = ProbeDesign(
            material=Material.PVAC_CNC,
            length=5.5e-3,
            width=140e-6,
            thickness=40e-6,
            geometry=ArrayGeometry.ARRAY_3D,
            safety_factor=2.0,
        )
        short_result = short.evaluate_insertion()
        long_result = long.evaluate_insertion()
        # Both succeed, but the longer one has lower margin
        assert short_result.regime == "success"
        assert long_result.regime == "success"
        assert long_result.margin < short_result.margin

    def test_soft_material_long_probe_fails(self) -> None:
        """PDMS (soft) with long length should buckle against 2D tissue."""
        probe = ProbeDesign(
            material=Material.PDMS,
            length=5.5e-3,
            width=200e-6,
            thickness=50e-6,
            geometry=ArrayGeometry.ARRAY_2D,
            safety_factor=2.0,
        )
        result = probe.evaluate_insertion()
        # PDMS E = 2 MPa, very low buckling resistance
        # 2D insertion force is 0.22 mN * 2 = 0.44 mN required
        assert result.regime == "buckling_failure"

    def test_tungsten_never_buckles(self) -> None:
        """Tungsten microwire has extremely high E, should always succeed."""
        probe = ProbeDesign(
            material=Material.TUNGSTEN,
            length=10e-3,  # Even 10mm length
            width=25e-6,   # 25 µm diameter microwire
            thickness=25e-6,
            geometry=ArrayGeometry.ARRAY_2D,
            safety_factor=5.0,
        )
        result = probe.evaluate_insertion()
        assert result.regime == "success"
        assert result.margin > 1.5  # Tungsten should survive even 10mm with 5x safety

    def test_pdms_buckles_easily(self) -> None:
        """PDMS is very soft, long probes should fail."""
        probe = ProbeDesign(
            material=Material.PDMS,
            length=5e-3,
            width=200e-6,
            thickness=50e-6,
            geometry=ArrayGeometry.ARRAY_2D,
            safety_factor=2.0,
        )
        result = probe.evaluate_insertion()
        # PDMS E = 2 MPa, very low buckling resistance
        assert result.critical_buckling_force < 0.1  # Less than 0.1 N

    def test_moment_of_inertia_rectangular(self) -> None:
        """Verify I = wh³/12 for rectangular cross-section."""
        probe = ProbeDesign(
            material=Material.PARYLENE_C,
            length=3e-3,
            width=100e-6,
            thickness=50e-6,
        )
        expected = (100e-6 * (50e-6) ** 3) / 12.0
        assert abs(probe.moment_of_inertia - expected) < 1e-30

    def test_effective_length_factor_fixed_pinned(self) -> None:
        """Fixed-pinned column should have K = 0.7."""
        probe = ProbeDesign(
            material=Material.SILICON,
            length=1e-3,
            width=100e-6,
            thickness=50e-6,
        )
        assert abs(probe.effective_length_factor - 0.7) < 1e-9


class TestEulerBuckling:
    """Verify Euler buckling formula implementation."""

    def test_formula_parylene_c(self) -> None:
        """Verify F_cr for a known Parylene-C probe."""
        probe = ProbeDesign(
            material=Material.PARYLENE_C,
            length=3e-3,
            width=100e-6,
            thickness=50e-6,
        )
        # F_cr = π²EI / (KL)²
        import math
        E = probe.youngs_modulus
        inertia = probe.moment_of_inertia
        K = probe.effective_length_factor
        L = probe.length
        expected = (math.pi ** 2 * E * inertia) / (K * L) ** 2
        assert abs(probe.critical_buckling_force() - expected) < 1e-20

    def test_longer_probe_lower_buckling_force(self) -> None:
        """Buckling force decreases with length squared."""
        short = ProbeDesign(
            material=Material.PVAC_CNC,
            length=2e-3,
            width=100e-6,
            thickness=50e-6,
        )
        long = ProbeDesign(
            material=Material.PVAC_CNC,
            length=4e-3,
            width=100e-6,
            thickness=50e-6,
        )
        # Doubling length should reduce F_cr by factor of 4 (L² in denominator)
        ratio = short.critical_buckling_force() / long.critical_buckling_force()
        assert abs(ratio - 4.0) < 0.1

    def test_thicker_probe_higher_buckling_force(self) -> None:
        """Increasing thickness should increase buckling force (h³ in I)."""
        thin = ProbeDesign(
            material=Material.PVAC_CNC,
            length=3e-3,
            width=100e-6,
            thickness=20e-6,
        )
        thick = ProbeDesign(
            material=Material.PVAC_CNC,
            length=3e-3,
            width=100e-6,
            thickness=40e-6,
        )
        # Doubling thickness should increase I by 8x (h³)
        ratio = thick.moment_of_inertia / thin.moment_of_inertia
        assert abs(ratio - 8.0) < 0.1


class TestArrayGeometry:
    """Test 2D vs 3D array force differences."""

    def test_3d_lower_force_than_2d(self) -> None:
        """3D arrays should have lower insertion force than 2D."""
        d3d = ProbeDesign(
            material=Material.PVAC_CNC,
            length=3e-3,
            width=140e-6,
            thickness=40e-6,
            geometry=ArrayGeometry.ARRAY_3D,
        )
        d2d = ProbeDesign(
            material=Material.PVAC_CNC,
            length=3e-3,
            width=140e-6,
            thickness=40e-6,
            geometry=ArrayGeometry.ARRAY_2D,
        )
        assert d3d.required_insertion_force() < d2d.required_insertion_force()

    def test_force_values_match_literature(self) -> None:
        """Verify empirical values match published data."""
        from src.physics.mechanics import _TISSUE_DATA

        d2d = _TISSUE_DATA[ArrayGeometry.ARRAY_2D]
        d3d = _TISSUE_DATA[ArrayGeometry.ARRAY_3D]

        # 2D: 0.22 ± 0.09 mN
        assert abs(d2d["mean_insertion_force"] - 0.22e-3) < 1e-8
        assert abs(d2d["std_insertion_force"] - 0.09e-3) < 1e-8

        # 3D: 0.14 ± 0.02 mN
        assert abs(d3d["mean_insertion_force"] - 0.14e-3) < 1e-8
        assert abs(d3d["std_insertion_force"] - 0.02e-3) < 1e-8


class TestInsertionResult:
    """Test result dataclass and margin calculations."""

    def test_margin_success(self) -> None:
        result = InsertionResult(
            regime="success",
            critical_buckling_force=1.0e-3,
            required_force=0.5e-3,
            insertion_force=0.25e-3,
            safety_factor=2.0,
            margin=2.0,
        )
        assert result.margin == 2.0

    def test_margin_failure(self) -> None:
        result = InsertionResult(
            regime="buckling_failure",
            critical_buckling_force=0.1e-3,
            required_force=0.5e-3,
            insertion_force=0.25e-3,
            safety_factor=2.0,
            margin=0.2,
        )
        assert result.margin < 1.0
