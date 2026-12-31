# Credibility tests

A fixed set of tests that compare BasisSimulator with exact answers, national reference data and
physical scanners. The documentation's Credibility page is built from these files.

- `tests.jl`: every test, with its question, method, limit and the reason for the limit.
- `run.jl`: runs them (a few minutes on a CPU) and writes `results.toml`.
- `bench/gammex472_fbp.csv`: physical and simulated values of the Gammex 472 phantom on five
  scanners, from MolloiLab/basis-verification (BasisSimulator v0.16.8, mean of three noise
  realizations). Each row is one measurement of one protocol.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. credibility/run.jl
```

## Rules, from the first release on

- A limit is written with its reason before the test is run. It is never changed to make a result pass.
- A failure is published like any other result.
- Every change to a test is listed in this file.
