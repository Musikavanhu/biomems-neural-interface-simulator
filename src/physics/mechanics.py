"""
Solid Mechanics and Neuro-Surgical Insertion Modeling

Models the physical insertion of neural probes into cortical tissue using
Euler buckling theory. Demonstrates mastery of material science, mechanical
tolerance, and cleanroom-relevant biophysics.

Key References:
- Euler buckling formula for thin beam columns
- Agarose 0.6 wt% brain phantom data
- 2D vs 3D array insertion force differentiation
- PVAc-CNC, Parylene-C, PDMS, Tungsten material properties
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import yaml

# ---------------------------------------------------------------------------
# Material library — biocompatible polymers and metals used in BioMEMS
# ---------------------------------------------------------------------------

class Material(str, Enum):
    """Common materials for neural probe fabrication."""
    PARYLENE_C = "parylene_c"
    PDMS = "pdms"
    PVAC_CNC = "pvac_cnc"
    TUNGSTEN = "tungsten"
    SILICON = "silicon"


# Young's Modulus in Pascals. Values from literature.
# Parylene-C: ~2.8-3.5 GPa (CVD-deposited)
# PDMS: ~0.5-3 MPa (highly dependent on base:crosslinker ratio)
# PVAc-CNC: ~1-5 GPa (nanocellulose reinforcement varies)
# Tungsten: ~411 GPa
# Silicon: ~130-185 GPa (orientation dependent)

_MATERIAL_PROPS: dict[str, dict] = {
    Material.PARYLENE_C: {
        "youngs_modulus": 3.2e9,       # Pa — 3.2 GPa
        "density": 1.2e3,               # kg/m³
        "description": "CVD-deposited polymer insulation, standard for implantable interfaces",
    },
    Material.PDMS: {
        "youngs_modulus": 2.0e6,        # Pa — 2 MPa (10:1 base:crosslinker)
        "density": 970,                  # kg/m³
        "description": "Silicone elastomer, ultra-flexible, often used for surface arrays",
    },
    Material.PVAC_CNC: {
        "youngs_modulus": 2.0e9,        # Pa — 2 GPa (nanocellulose-reinforced)
        "density": 1.15e3,               # kg/m³
        "description": "Polyvinyl acetate-nanocellulose composite, bioelectromechanically compatible",
    },
    Material.TUNGSTEN: {
        "youngs_modulus": 411e9,        # Pa — 411 GPa
        "density": 19300,                # kg/m³
        "description": "High-stiffness microwire, etched or electroformed, prone to chronic rejection",
    },
    Material.SILICON: {
        "youngs_modulus": 160e9,        # Pa — 160 GPa (average orientation)
        "density": 2330,                 # kg/m³
        "description": "Standard MEMS substrate, often coated with polymer for biocompatibility",
    },
}


# ---------------------------------------------------------------------------
# Tissue phantom data — empirical insertion forces from agarose testing
# ---------------------------------------------------------------------------

# Average insertion force per shank (in Newtons)
# Source: "Mechanical characterization of compliant neural probes"
# 2D arrays: 0.22 ± 0.09 mN per shank
# 3D arrays: 0.14 ± 0.02 mN per shank

class ArrayGeometry(str, Enum):
    """Probe array geometry affecting insertion mechanics."""
    ARRAY_2D = "2d"
    ARRAY_3D = "3d"


_TISSUE_DATA: dict[str, dict] = {
    ArrayGeometry.ARRAY_2D: {
        "mean_insertion_force": 0.22e-3,   # 0.22 mN in Newtons
        "std_insertion_force": 0.09e-3,    # ±0.09 mN
        "shear_force_1_5mm": 0.34e-3,      # 0.34 mN at 1.5mm depth
        "shear_std_1_5mm": 0.17e-3,
    },
    ArrayGeometry.ARRAY_3D: {
        "mean_insertion_force": 0.14e-3,   # 0.14 mN in Newtons
        "std_insertion_force": 0.02e-3,    # ±0.02 mN
        "shear_force_1_5mm": 0.26e-3,      # 0.26 mN at 1.5mm depth
        "shear_std_1_5mm": 0.04e-3,
    },
}


# ---------------------------------------------------------------------------
# Probe design dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProbeDesign:
    """A single neural probe shank with configurable physical properties.

    Parameters follow Euler buckling theory for a thin uniform beam with
    one end fixed (robotic head) and the other end pinned (tissue surface).

    Args:
        material: Material defining Young's Modulus.
        length: Unsupported length penetrating tissue (meters).
        width: Cross-sectional width (meters).
        thickness: Cross-sectional thickness (meters).
        geometry: 2D or 3D array geometry for force lookups.
        safety_factor: Required margin above insertion force (default 2.0).

    Example:
        >>> probe = ProbeDesign(
        ...     material=Material.PVAC_CNC,
        ...     length=3e-3,      # 3 mm
        ...     width=140e-6,     # 140 µm
        ...     thickness=40e-6,  # 40 µm
        ...     geometry=ArrayGeometry.ARRAY_3D,
        ... )
        >>> result = probe.evaluate_insertion()
        >>> print(result.regime)  # 'success' or 'buckling_failure'
    """

    material: Material
    length: float  # meters
    width: float   # meters
    thickness: float  # meters
    geometry: ArrayGeometry = ArrayGeometry.ARRAY_3D
    safety_factor: float = 2.0

    @property
    def youngs_modulus(self) -> float:
        """Young's Modulus in Pascals."""
        return float(_MATERIAL_PROPS[self.material]["youngs_modulus"])

    @property
    def moment_of_inertia(self) -> float:
        """Area moment of inertia for rectangular cross-section (m⁴).

        I = w * h³ / 12 for a rectangular beam.
        """
        return (self.width * self.thickness ** 3) / 12.0

    @property
    def effective_length_factor(self) -> float:
        """Column effective length factor K.

        Fixed-pinned boundary condition: K = 0.7
        (one end attached to robotic head, other pinned against tissue)
        """
        return 0.7

    def critical_buckling_force(self) -> float:
        """Calculate Euler critical buckling force (Newtons).

        F_cr = π²EI / (KL)²

        For fixed-pinned column: K = 0.7

        Returns:
            Critical buckling force in Newtons.
        """
        k = self.effective_length_factor
        return (math.pi ** 2 * self.youngs_modulus * self.moment_of_inertia) / (k * self.length) ** 2

    def required_insertion_force(self) -> float:
        """Get empirical insertion force for the probe's array geometry (Newtons).

        Returns:
            Mean insertion force from agarose phantom data.
        """
        tissue = _TISSUE_DATA[self.geometry]
        return float(tissue["mean_insertion_force"])

    def insertion_force_with_safety(self) -> float:
        """Required buckling threshold with safety factor applied."""
        return self.required_insertion_force() * self.safety_factor

    def evaluate_insertion(self) -> InsertionResult:
        """Evaluate whether the probe design survives insertion.

        Regime 1 (Success): F_cr >= F_insertion * safety_factor
        Regime 2 (Buckling Failure): F_cr < F_insertion * safety_factor

        Returns:
            InsertionResult with regime classification and margin.
        """
        f_cr = self.critical_buckling_force()
        f_required = self.insertion_force_with_safety()

        if f_cr >= f_required:
            regime: Literal["success", "buckling_failure"] = "success"
        else:
            regime = "buckling_failure"

        margin = f_cr / f_required if f_required > 0 else float("inf")

        return InsertionResult(
            regime=regime,
            critical_buckling_force=f_cr,
            required_force=f_required,
            insertion_force=self.required_insertion_force(),
            safety_factor=self.safety_factor,
            margin=margin,
        )


@dataclass
class InsertionResult:
    """Result of an insertion evaluation."""
    regime: Literal["success", "buckling_failure"]
    critical_buckling_force: float  # Newtons
    required_force: float            # Newtons (with safety factor)
    insertion_force: float           # Newtons (raw tissue data)
    safety_factor: float
    margin: float                    # F_cr / F_required (>= 1.0 means success)


# ---------------------------------------------------------------------------
# YAML-based configuration for dynamic parameter testing
# ---------------------------------------------------------------------------

def load_probe_from_yaml(config_path: str) -> ProbeDesign:
    """Load a ProbeDesign from a YAML configuration file.

    Args:
        config_path: Path to YAML file with probe parameters.

    Example YAML::

        material: pvac_cnc
        length_m: 0.003
        width_m: 0.000140
        thickness_m: 0.000040
        geometry: 3d
        safety_factor: 2.0
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    return ProbeDesign(
        material=Material(cfg["material"]),
        length=float(cfg["length_m"]),
        width=float(cfg["width_m"]),
        thickness=float(cfg["thickness_m"]),
        geometry=ArrayGeometry(cfg.get("geometry", "3d")),
        safety_factor=float(cfg.get("safety_factor", 2.0)),
    )


# ---------------------------------------------------------------------------
# CLI entry point — quick demo
# ---------------------------------------------------------------------------

def main() -> None:
    """Demo: evaluate a PVAc-CNC probe against agarose phantom data."""
    print("=" * 60)
    print("BioMEMS Neural Interface Simulator — Solid Mechanics")
    print("=" * 60)

    # Short probe — 3mm length (should succeed)
    short_probe = ProbeDesign(
        material=Material.PVAC_CNC,
        length=3e-3,
        width=140e-6,
        thickness=40e-6,
        geometry=ArrayGeometry.ARRAY_3D,
    )
    result = short_probe.evaluate_insertion()

    print(f"\n{'='*40}")
    print("SHORT PROBE (3mm, PVAc-CNC, 3D array)")
    print(f"{'='*40}")
    print(f"  Material:        {short_probe.material.value}")
    print(f"  E (Young's):     {short_probe.youngs_modulus:.2e} Pa")
    print(f"  I (inertia):     {short_probe.moment_of_inertia:.2e} m⁴")
    print(f"  F_cr (buckling): {result.critical_buckling_force*1e3:.3f} mN")
    print(f"  F_insertion:     {result.insertion_force*1e3:.3f} mN")
    print(f"  Safety factor:   {result.safety_factor}x → requires {result.required_force*1e3:.3f} mN")
    print(f"  Margin:          {result.margin:.2f}x")
    print(f"  → REGIME: {result.regime.upper()}")

    # Long thin probe — 5.5mm PDMS (should fail — soft material)
    long_probe = ProbeDesign(
        material=Material.PDMS,
        length=5.5e-3,
        width=200e-6,
        thickness=50e-6,
        geometry=ArrayGeometry.ARRAY_2D,
    )
    result2 = long_probe.evaluate_insertion()

    print(f"\n{'='*40}")
    print("LONG PROBE (5.5mm, PDMS, 2D array)")
    print(f"={'='*40}")
    print(f"  Material:        {long_probe.material.value}")
    print(f"  E (Young's):     {long_probe.youngs_modulus:.2e} Pa")
    print(f"  I (inertia):     {long_probe.moment_of_inertia:.2e} m⁴")
    print(f"  F_cr (buckling): {result2.critical_buckling_force*1e3:.3f} mN")
    print(f"  F_insertion:     {result2.insertion_force*1e3:.3f} mN")
    print(f"  Safety factor:   {result2.safety_factor}x → requires {result2.required_force*1e3:.3f} mN")
    print(f"  Margin:          {result2.margin:.2f}x")
    print(f"  → REGIME: {result2.regime.upper()}")

    # Compare 2D vs 3D
    print(f"\n{'='*40}")
    print("2D vs 3D INSERTION FORCE COMPARISON")
    print(f"{'='*40}")
    d2 = _TISSUE_DATA[ArrayGeometry.ARRAY_2D]
    d3 = _TISSUE_DATA[ArrayGeometry.ARRAY_3D]
    print(f"  2D arrays: {d2['mean_insertion_force']*1e3:.2f} ± {d2['std_insertion_force']*1e3:.2f} mN per shank")
    print(f"  3D arrays: {d3['mean_insertion_force']*1e3:.2f} ± {d3['std_insertion_force']*1e3:.2f} mN per shank")
    print(f"  Shear at 1.5mm — 2D: {d2['shear_force_1_5mm']*1e3:.2f} mN, 3D: {d3['shear_force_1_5mm']*1e3:.2f} mN")

    print()


if __name__ == "__main__":
    main()
