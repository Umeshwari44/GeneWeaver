# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

GeneWeaver is a CRISPR off-target alignment engine that searches genome sequences for potential guide RNA binding sites. It scans both DNA strands, supports configurable PAM sequences and mismatches, and calculates off-target scores.

The main alignment engine uses vectorized NumPy operations and can use CuPy when a compatible NVIDIA GPU is available. The project also includes a Numba CUDA mismatch kernel and Dask-based distributed processing.

## Features

- Scans both strands of multi-contig FASTA genomes.
- Supports `.fa`, `.fasta`, and `.gz` FASTA files.
- Configurable PAM sequences using IUPAC nucleotide codes (default: `NGG`).
- Configurable maximum mismatch count (default: 4).
- Treats ambiguous `N` bases in the genome as mismatches.
- Reports genomic coordinates, strand, mismatch positions, and PAM.
- Calculates MIT off-target scores.
- Includes an experimental PAM-proximity score (0–100).
- Provides guide-specificity scoring.
- Supports NumPy CPU processing and optional CuPy GPU acceleration.
- Includes a Numba CUDA mismatch-counting kernel.
- Includes Dask-based distributed processing.
- Includes BioPython-based FASTA processing.
- Provides synthetic data generation and an end-to-end demo.

## Installation

Python 3.10 or later is required.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## GPU and CPU support

GeneWeaver uses NumPy as its CPU backend and can use CuPy when a compatible NVIDIA GPU and CUDA environment are available.

Optional CuPy installation (choose the wheel matching your CUDA version):

```bash
pip install cupy-cuda12x
```

Check the selected backend:

```bash
python -m geneweaver info
```

To force CPU execution:

```bash
python -m geneweaver info --cpu
```

The project also contains a separate Numba CUDA mismatch kernel. CUDA simulator mode can be used for testing without physical NVIDIA GPU hardware:

```powershell
$env:NUMBA_ENABLE_CUDASIM="1"
python -m pytest -v
```

CUDA simulator results do not represent physical GPU performance.

## Quick start

Run the end-to-end synthetic demonstration:

```bash
python -m geneweaver demo
```

Generate a synthetic genome and guide files:

```bash
python -m geneweaver generate-data --out-dir data
```

Search a genome:

```bash
python -m geneweaver search --genome data/sample_genome.fa --guides data/sample_guides.txt --pam NGG --max-mismatches 4 --out results/hits.csv
```

### Command-line commands

| Command | Description |
|---|---|
| `info` | Displays the selected compute backend. |
| `search` | Searches a genome FASTA for guide binding sites. |
| `generate-data` | Generates synthetic genome data with planted sites. |
| `demo` | Runs a synthetic end-to-end search and recall check. |

### Search options

- `--genome`: Input genome FASTA file (required).
- `--guides`: Guide list or FASTA file (required).
- `--pam`: PAM sequence; default is `NGG`.
- `--max-mismatches`: Maximum allowed mismatches; default is 4.
- `--out`: Output CSV path.
- `--cpu`: Force CPU execution.
- `--fp16`: Use float16 matrix multiplication where supported.

### Guide file format

A guide list can contain a guide name followed by a tab and its 20-nucleotide sequence:

```text
guide1    AGCGCTATGGGATTGTAAAT
guide2    GACGTCAGTACGTTAGCCAT
```

FASTA-format guide files are also supported.

## Scoring

GeneWeaver reports two scores:

- **MIT off-target score:** Uses mismatch-position weighting to estimate potential off-target activity.
- **PAM-proximity score:** An experimental heuristic that assigns penalties according to mismatch position relative to the PAM.

The PAM-proximity score is experimental and should not be interpreted as a clinically validated prediction model.

## CSV output

The search results are written to CSV.

Output columns:

`guide_id, guide_seq, contig, start, end, strand, mismatches, mismatch_positions, site_seq, pam, score, pam_score`

The output includes genomic coordinates, mismatch information, the identified PAM, the MIT score, and the experimental PAM-proximity score.

## Python API

```python
from geneweaver import OffTargetSearcher

searcher = OffTargetSearcher(
    {"g1": "AGCGCTATGGGATTGTAAAT"},
    pam="NGG",
    max_mismatches=4
)

hits = searcher.search_fasta("genome.fa")
```

## Tests

Run the complete test suite:

```bash
python -m pytest -v
```

The current test suite contains 59 tests. CUDA-related tests can be run with the Numba CUDA simulator enabled:

```powershell
$env:NUMBA_ENABLE_CUDASIM="1"
python -m pytest -v
```

## Project structure

```text
geneweaver/
    backend.py
    biopython_pipeline.py
    cli.py
    cuda_engine.py
    dask_engine.py
    encoding.py
    engine.py
    io.py
    naive.py
    scoring.py
    synthetic.py

tests/
    test_biopython_pipeline.py
    test_core.py
    test_cuda_engine.py
    test_dask_engine.py

benchmarks/
data/
docs/
results/
README.md
requirements.txt
pyproject.toml
```

## Limitations

- The alignment currently supports substitution mismatches, not DNA/RNA bulges or insertions and deletions.
- The synthetic dataset is intended for testing and demonstration, not biological validation.
- Whole-contig processing can require substantial memory for large genomes.
- Physical NVIDIA GPU execution and performance have not been verified in the development environment.
- The PAM-proximity score is an experimental heuristic, not a validated biological scoring model.

## Project objective

GeneWeaver demonstrates CRISPR off-target alignment using vectorized sequence processing, CPU/GPU backend selection, CUDA kernel development, distributed processing, and mismatch-based scoring.
