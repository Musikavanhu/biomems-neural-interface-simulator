# BioMEMS Neural Interface Simulator

Closed-loop biophysical and computational simulator for 3D microelectrode arrays. Models the complete lifecycle of a neurotechnology implant — from physical insertion through chronic degradation to real-time signal decoding failure.

## What This Does

This framework sequentially passes data through five biophysical and computational constraints, creating a digital twin for neural probe operation:

```
[Insertion Mechanics] → [Electrochemical Interface] → [Microfluidics] → [Data Ingestion] → [Spike Sorting]
       ↑                                                                                              ↓
       └────────────────────── [Closed-Loop: SNR Decay → Localization Failure] ────────────────────┘
```

**Core Thesis:** Physical BioMEMS failure (glial scarring, electrode corrosion, mechanical buckling) directly correlates with software decoding failure. This simulator makes that invisible chain visible.

## Subsystems

| # | Subsystem | What It Models | Career Competency |
|---|-----------|----------------|-------------------|
| 1 | Solid Mechanics | Euler buckling, tissue insertion forces, 2D/3D array geometry | Material science, cleanroom physics |
| 2 | Electrochemical Degradation | Randles circuit EIS, CPE modeling, impedance drift over time | Biocompatible fabrication, sputtering |
| 3 | Microfluidics | Drug diffusion, anti-inflammatory delivery, bio-fouling mitigation | Microfluidic networks, particle dynamics |
| 4 | Data Ingestion | BrainFlow mock → PhysioNet EDF → Allen Neuropixels NWB (1.2 TB from S3) | Big data architecture, ETL pipelines |
| 5 | Spike Sorting | Monopolar triangulation on 3D FCC arrays, real-time source localization | Real-time ML, edge computing |

## Quick Start

```bash
# Clone and set up
git clone https://github.com/Musikavanhu/biomems-neural-interface-simulator.git
cd biomems-neural-interface-simulator
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run mock data streaming (Phase 2)
python -m src.data_ingestion.mock_stream

# Run insertion mechanics check (Phase 3)
python -m src.physics.mechanics
```

## Motivation

This project demonstrates the intersection of physical microfabrication and computational signal processing — the two competencies that define modern neurotechnology engineering. Each subsystem maps to a real engineering discipline:

- **Solid Mechanics** → Material science & cleanroom tolerance analysis (semiconductor fabrication)
- **Electrochemical Degradation** → Biocompatible surface processes & impedance characterization (BioMEMS assembly)
- **Microfluidics** → Closed-loop therapeutic delivery & particle dynamics (advanced BioMEMS)
- **Data Ingestion** → High-bandwidth ETL pipelines & cloud-native data warehousing (data engineering)
- **Spike Sorting** → Real-time machine learning & edge-compute signal processing (systems architecture)

The closed-loop design — where physical degradation propagates through to software decoding failure — mirrors the architecture of production Brain-Machine Interfaces. Use this as a learning platform, a teaching tool, or a foundation for your own neuro-informatics research.

## Project Structure

```
src/
├── physics/
│   ├── mechanics.py          # Euler buckling, insertion force modeling
│   ├── electrochemistry.py   # Randles circuit, EIS, CPE
│   └── microfluidics.py      # Drug diffusion, bio-fouling
├── data_ingestion/
│   ├── mock_stream.py        # BrainFlow synthetic board streaming
│   ├── physionet_loader.py   # EDF/WFDB ingestion
│   └── allen_loader.py       # Neuropixels NWB from S3
├── signal_processing/
│   ├── preprocessor.py       # Artifact scrubbing, CMR
│   └── triangulation.py      # 3D spike source localization
└── visualization/
    └── real_time.py          # FuncAnimation dashboards
tests/
├── test_mechanics.py
├── test_electrochemistry.py
└── test_streaming.py
```

## Data Sources

- **Tier 1:** BrainFlow synthetic board (local, no internet required)
- **Tier 2:** PhysioNet (EEG Motor Imagery, Auditory Evoked Potential, RSVP)
- **Tier 3:** Allen Brain Observatory Neuropixels Visual Coding (AWS S3, NWB format)

## Key References

- [Neuralink US12248629B2](https://patents.google.com/patent/US12248629B2) — Input multiplexing
- [Neuralink EP3996593B1](https://patents.google.com/patent/EP3996593B1) — Real-time spike detection
- [Mechanical characterization of compliant neural probes](https://www.biorxiv.org/) — Insertion regimes
- [Real-time spike sorting with 3D neural probe](https://www.biorxiv.org/) — Triangulation localization
- [Benchmarking spike source localization algorithms](https://journals.plos.org/ploscompbiol/) — PLOS Comp Biol

## License

MIT
