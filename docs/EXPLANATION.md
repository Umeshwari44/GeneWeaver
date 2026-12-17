# GeneWeaver: Full Technical Explanation

## 1. Project Overview

GeneWeaver is a CRISPR-Cas9 off-target search engine. It scans DNA sequences to identify locations that match a guide RNA, including locations with a limited number of mismatches.

The project focuses on efficient genome searching using NumPy array operations, optional CuPy GPU acceleration, Numba CUDA kernels, and Dask distributed processing.

## 2. Biological Background

- CRISPR-Cas9 is a gene-editing system that can cut DNA at a selected location.
- A guide RNA (gRNA) directs Cas9 to a matching DNA sequence.
- The common SpCas9 system uses a PAM sequence called NGG, where N represents any nucleotide.
- Sometimes Cas9 may also recognize similar DNA sequences containing mismatches. These are called off-target sites.
- GeneWeaver searches a genome for potential target and off-target locations.

## 3. Main Search Algorithm

The main search engine is implemented in `geneweaver/engine.py`.

### Step 1: DNA Encoding

DNA bases are represented numerically:

- A = 0
- C = 1
- G = 2
- T = 3
- N or other ambiguous bases = 4

This encoding is implemented in `encoding.py`.

### Step 2: PAM Scanning

The engine identifies candidate DNA locations followed by a valid PAM sequence.

For the default NGG PAM, the last two bases must be G and G, while the first base can be any nucleotide.

This reduces the number of locations that need further comparison.

### Step 3: Candidate Extraction

The engine extracts the 20-nucleotide protospacer sequence preceding each PAM.

These candidate sequences are processed together using NumPy or CuPy arrays.

### Step 4: One-Hot Encoding

Each nucleotide is converted into a four-element representation.

For example:

- A = [1, 0, 0, 0]
- C = [0, 1, 0, 0]
- G = [0, 0, 1, 0]
- T = [0, 0, 0, 1]

Each 20-base sequence is represented using 80 values.

Unknown bases are represented by zeros and therefore count as mismatches during comparison.

### Step 5: Matrix Multiplication

The engine uses matrix multiplication to compare multiple candidate sites against multiple guide sequences.

This reduces the need for individual Python loops and makes large batches of comparisons efficient.

The mismatch count is calculated for each candidate-guide pair. Candidates exceeding the configured mismatch limit are filtered out.

### Step 6: Reverse-Strand Searching

The engine also searches the reverse complement of each DNA contig.

The resulting coordinates are mapped back to the original genome so that hits can be reported with their correct strand and positions.

### Step 7: Memory Management

The engine processes candidate sites in chunks to control memory usage.

The `chunk_sites` and `matrix_budget` settings help limit the size of intermediate comparison matrices.

## 4. Compute Backend

The backend is implemented in `geneweaver/backend.py`.

GeneWeaver supports:

- **NumPy:** CPU-based array processing.
- **CuPy:** GPU-based array processing when a compatible CUDA device is available.

The backend automatically checks for GPU availability. If a compatible GPU is unavailable, it falls back to NumPy on the CPU.

The main search engine uses the shared NumPy/CuPy array interface.

## 5. Scoring System

GeneWeaver includes two scoring approaches.

### MIT Off-Target Score

The MIT off-target scoring method estimates the potential importance of mismatches based on their positions in the guide sequence.

The implementation is in `geneweaver/scoring.py`.

- A perfect match receives a score of 100.
- Mismatches reduce the score.
- Mismatch positions and distances between mismatches influence the result.

The MIT weights account for positional differences across the 20-nucleotide guide sequence.

### Guide Specificity

Guide specificity is calculated using:

`10000 / (100 + sum of off-target scores)`

A higher specificity score indicates fewer or less significant predicted off-target matches within the configured mismatch limit.

### Mismatch Classification

GeneWeaver also classifies mismatch positions into two regions:

- Distal region: positions 1–10.
- Seed region: positions 11–20.

This is the project's coarse mismatch classification.

### Experimental PAM Proximity Score

GeneWeaver includes an additional experimental score called `pam_proximity_score`.

It applies different penalties according to mismatch location:

- Positions 1–10: penalty of 1.
- Positions 11–15: penalty of 2.
- Positions 16–20: penalty of 3.

The score is calculated using:

`max(0, 100 - 10 × total penalty)`

This is a project-specific heuristic, not a validated biological prediction model. It is included as an experimental feature.

The resulting `pam_score` is also included in the CSV output.

## 6. Project File Structure

| File | Purpose |
|---|---|
| `backend.py` | Selects CPU or GPU compute backend. |
| `encoding.py` | DNA encoding, reverse complement, and PAM masks. |
| `engine.py` | Main PAM scanning and off-target search engine. |
| `scoring.py` | MIT scoring, specificity, mismatch classification, and PAM proximity score. |
| `io.py` | FASTA and guide input, CSV output. |
| `naive.py` | Brute-force reference implementation. |
| `synthetic.py` | Generates synthetic genomes and planted target sites. |
| `biopython_pipeline.py` | FASTA processing using BioPython. |
| `cuda_engine.py` | Standalone Numba CUDA mismatch-comparison kernels. |
| `dask_engine.py` | Distributed genome-processing functionality using Dask. |
| `cli.py` | Command-line interface. |
| `__main__.py` | Package entry point. |

## 7. CUDA and Distributed Processing

### Numba CUDA

The `cuda_engine.py` module contains CUDA kernels for mismatch counting, including pairwise and all-pairs comparisons.

The kernels were tested using Numba's CUDA simulator because a compatible NVIDIA CUDA device was unavailable on the development machine.

Therefore, the tests demonstrate simulated kernel correctness, not real GPU performance.

These standalone kernels are separate from the main NumPy/CuPy search pipeline.

### Dask

The `dask_engine.py` module supports distributed genome processing.

It divides genome processing into chunks and distributes work across Dask workers.

A local benchmark used:

- Two contigs.
- 500,000 base pairs in total.
- 10,000-base-pair chunks.
- Two Dask workers.

The output was verified against the CPU processing output.

The Dask version was slower for this small workload because worker startup and scheduling introduce overhead. Distributed processing is intended for workloads where parallelism can offset that overhead.

## 8. Testing and Validation

The project includes tests for the core search engine, BioPython pipeline, CUDA kernels, and Dask processing.

The latest full test run completed with:

**64 passed**

CUDA tests were run with the CUDA simulator enabled.

### Synthetic Genome Validation

A synthetic genome was generated with 25 known planted target sites.

The search engine recovered:

- Known planted sites: 25
- Recovered sites: 25
- Missing sites: 0

This demonstrates successful recovery of the planted synthetic sites. It does not establish biological accuracy on real genomes.

## 9. Benchmark Results

### Main CPU Benchmark

The benchmark compares the pure-Python brute-force implementation with the main GeneWeaver CPU engine.

| Genome size | Brute-force time | GeneWeaver CPU time |
|---|---:|---:|
| 100,000 bp | 0.30 s | 0.01 s |
| 1,000,000 bp | Not run | 0.05 s |
| 10,000,000 bp | Not run | 0.55 s |
| 50,000,000 bp | Not run | 2.53 s |

The brute-force and main engine outputs were verified as identical for the 100,000 bp comparison.

GPU timings were unavailable because the development machine did not have a compatible CUDA device.

### Dask Benchmark

For the 500,000 bp local workload:

- Median CPU time: 0.0053 seconds.
- Median Dask time: 0.1996 seconds.
- Output verification: Passed.

Dask overhead made it slower for this small local workload.

### FASTA Processing Optimization

An earlier local benchmark compared the original FASTA processing approach with the optimized array-processing pipeline.

- Previous median: 0.019339 seconds.
- Optimized median: 0.009699 seconds.

These are historical local measurements.

## 10. Running GeneWeaver

Run commands from the project root.

### Display Help

`python -m geneweaver.cli --help`

### Run the Demo

`python -m geneweaver.cli demo --length 100000 --seed 42 --cpu`

### Generate Synthetic Data

`python -m geneweaver.cli generate-data --out-dir test_data --length 100000 --contigs 2 --guides 5 --seed 42`

### Search the Generated Genome

`python -m geneweaver.cli search --genome .\test_data\sample_genome.fa --guides .\test_data\sample_guides.txt --max-mismatches 4 --out .\test_data\search_results.csv --cpu`

### Run the Test Suite

For CUDA simulator tests:

`$env:NUMBA_ENABLE_CUDASIM="1"`

Then run:

`python -m pytest -q`

## 11. Limitations and Future Improvements

Current limitations:

- No insertion or deletion (bulge) support.
- MIT scoring is an established but older scoring approach.
- The experimental PAM proximity score is not biologically validated.
- Real GPU performance was not tested on the development machine.
- Large genome processing may require significant memory.
- Dask overhead can outweigh its benefits for small workloads.

Possible future improvements:

- Support DNA and RNA bulges.
- Add CFD scoring.
- Improve streaming for large genomes.
- Evaluate performance on real CUDA hardware.
- Explore multi-GPU processing.
- Introduce seed-based indexing to reduce candidate comparisons.
- Develop a web interface or REST API.

## 12. Important Review Questions

**Why use one-hot encoding and matrix multiplication?**

They allow many guide and candidate sequences to be compared together using efficient array operations instead of individual Python loops.

**Why scan the PAM first?**

Cas9 requires a compatible PAM. Filtering by PAM reduces unnecessary sequence comparisons.

**How is the reverse strand handled?**

The reverse complement is searched separately, and the resulting coordinates are mapped back to the original contig.

**How do you validate the search engine?**

The tests compare the optimized engine against a brute-force reference implementation. Synthetic validation also checks recovery of known planted sites.

**What happens if a GPU is unavailable?**

The backend automatically falls back to NumPy on the CPU.

**What is the difference between the MIT score and PAM proximity score?**

The MIT score uses position-dependent weights and mismatch distribution. The PAM proximity score is an additional experimental heuristic that applies penalties based on mismatch position.

**Is the CUDA implementation tested on a real GPU?**

No. The CUDA kernels were tested using Numba's CUDA simulator because compatible GPU hardware was unavailable.

**Why was Dask slower in the local benchmark?**

The benchmark workload was small, so worker startup and scheduling overhead exceeded the benefit of parallel processing.

**What are the main limitations?**

The current implementation does not support bulges, real GPU performance has not been measured, and the experimental PAM score requires further biological validation.

## 13. Conclusion

GeneWeaver combines sequence encoding, PAM scanning, matrix-based mismatch comparison, scoring, and optional compute acceleration into a CRISPR off-target search pipeline.

The project demonstrates CPU-based search, optional GPU backend selection, standalone CUDA kernels, distributed processing, automated testing, synthetic validation, and benchmarking.

The results establish the functionality tested in the current development environment while identifying areas that require further validation and optimization.
