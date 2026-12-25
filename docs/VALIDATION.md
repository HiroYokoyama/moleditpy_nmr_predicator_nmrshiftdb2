# Validation and benchmarks

[Back to the README](../README.md) · [Search architecture](../ARCHITECTURE.md)

The pinned export contains 58,187 records. The accepted subset and exact counts
are in [provenance.json](https://github.com/HiroYokoyama/moleditpy_nmr_predicator_nmrshiftdb2/blob/v4.2.0/nmr_predicator_nmrshiftdb2/data/provenance.json). Validation holds out entire nonstereochemical
molecular connectivities, including duplicate spectra and stereoisomers, so a
held-out molecule cannot also supply exact-structure or local training references.

| Solvent | Accepted spectra | 1H coverage | 1H MAE / ppm | 13C coverage | 13C MAE / ppm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Acetone-d6 | 207 | 26.1% | 0.103 | 33.9% | 1.957 |
| C6D6 | 98 | 0.0% | — | 4.4% | 0.825 |
| CCl4 | 109 | 10.0% | 0.303 | 32.0% | 1.256 |
| CD3CN | 35 | 0.0% | — | 1.5% | 0.700 |
| CD3OD | 382 | 26.1% | 0.106 | 36.0% | 1.404 |
| CDCl3 | 3321 | 49.6% | 0.130 | 45.5% | 1.675 |
| D2O | 834 | 48.6% | 0.202 | 33.0% | 4.438 |
| DMSO-d6 | 481 | 29.8% | 0.340 | 42.3% | 1.999 |
| Pyridine-d5 | 103 | 9.1% | 0.065 | 25.8% | 1.094 |
| THF-d8 | 12 | — | — | — | — |

Errors refer only to supported targets. This is an internal held-out split of
one public export, not an independent experimental cohort or validation of
stereospecific H predictions. A dash means no supported held-out target or no
held-out data; it is not a successful accuracy estimate. RMSE, denominators and
per-radius results are in [provenance.json](https://github.com/HiroYokoyama/moleditpy_nmr_predicator_nmrshiftdb2/blob/v4.2.0/nmr_predicator_nmrshiftdb2/data/provenance.json). The shipped index then uses
the full accepted subset, including exact-stereostructure references. Coverage of an individual
molecule may be lower or higher than this table.

## Shifts filled from all solvents

Sites without a reference in the selected solvent are filled from an index that
pools all solvents. Held-out results of that index alone, in the same kind of split:

| Index | Accepted spectra | 1H coverage | 1H MAE / ppm | 13C coverage | 13C MAE / ppm |
| --- | ---: | ---: | ---: | ---: | ---: |
| All solvents | 46395 | 72.4% | 0.163 | 68.7% | 1.812 |

It is tested on more and other molecules than the CDCl3 row above, so the two rows
are not a like-for-like comparison. The error of the filled sites alone, and of the
fallback within each solvent, was not measured; it may be larger, because those are
the sites with fewer references, and larger again in solvents that shift signals
strongly, such as C6D6 and D2O. Details are in
[provenance_pooled.json](https://github.com/HiroYokoyama/moleditpy_nmr_predicator_nmrshiftdb2/blob/v4.2.0/nmr_predicator_nmrshiftdb2/data/provenance_pooled.json).

## Regression checks

The release checks cover complete, partial and absent references, including an
aromatic, saturated ring, ester, alkene, chiral acid and different solvents.
Across the 20 molecule/nucleus combinations below, shifts, reference ranges,
reference counts, atom assignments and unsupported-site lists match the verified
v4 regression baseline. This table is for the selected solvent alone, without
filling from all solvents. The input molecule remains unchanged. Automated tests
also enforce these coverage and assignment cases.

| Molecule | Solvent | Supported 1H / total | Supported 13C / total |
| --- | --- | ---: | ---: |
| Benzene | CDCl3 | 6/6 | 6/6 |
| Toluene | CDCl3 | 8/8 | 7/7 |
| Ethyl acetate | CDCl3 | 8/8 | 4/4 |
| Cyclohexane | CDCl3 | 12/12 | 6/6 |
| Ethyl E-crotonate | CDCl3 | 10/10 | 6/6 |
| Ethyl Z-crotonate | CDCl3 | 8/10 | 3/6 |
| Ethanol | CDCl3 | 5/6 | 0/2 |
| Ethanol | D2O | 5/6 | 2/2 |
| Lactic acid | D2O | 0/6 | 0/3 |
| Aspirin | CDCl3 | 7/8 | 9/9 |

This checks functional stability and reference coverage, not independent
prediction accuracy. Zero support returns an explicit reference-unavailable
message; partial support leaves missing sites unsupported. Exchangeable protons
remain outside the model. In the application, missing carbon-bound sites are filled
from all solvents unless that option is cleared.

## Example: ethyl (E)-crotonate

Ethyl (E)-crotonate, `CCOC(=O)/C=C/C`, CDCl3. The reference search returns all **10 1H
nuclei** and all **6 13C nuclei**, with no unsupported sites in this example.
The exact reference is experimental SDF record **10015845**. All displayed sites
come from one independent molecular reference; equal min/max values here do not
establish zero prediction error. This is an in-database lookup/assignment and
performance check, not independent accuracy validation.

![Ethyl (E)-crotonate: current 1H results, couplings and reference evidence](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_nmr_predicator_nmrshiftdb2/v4.0.3/img/coupling.png)

| 1H group | Shift / ppm | Reference range / ppm | Independent molecules | Mult. |
| --- | ---: | --- | ---: | --- |
| Ethyl CH3 | 1.26 | 1.26–1.26 | 1 | t |
| OCH2 | 4.16 | 4.16–4.16 | 1 | q |
| Alpha vinyl CH | 5.82 | 5.82–5.82 | 1 | d |
| Beta vinyl CH | 6.95 | 6.95–6.95 | 1 | dq |
| Alkene CH3 | 1.86 | 1.86–1.86 | 1 | d |

![Ethyl (E)-crotonate: current 13C results](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_nmr_predicator_nmrshiftdb2/v4.0.3/img/main.png)

The 13C values are 14.4, 60.0, 166.3, 123.2, 144.2 and 17.9 ppm in the benchmark's
atom order. The screenshots show actual version 4 result dialogs.

Local benchmark, Python 3.13 / RDKit 2026.03.6 (median milliseconds):

| Operation | 1H / ms | 13C / ms |
| --- | ---: | ---: |
| Cold index cache: prediction | 55.89 | 55.40 |
| Warm cache: prediction | 1.03 | 1.00 |
| Prediction + coupling, existing 3D | 1.62 | 1.11 |
| Prediction + coupling, 2D input including embedding | 6.05 | 0.96 |

Warm prediction uses 100 repetitions; coupling uses 20 with 3D and 10 with 2D.
Cold measurements clear the Python index cache, not the operating system disk
cache. Imports, application startup and plotting are excluded. Reproduce with:

```sh
python scripts/benchmark_reference.py --output benchmark.json
```

