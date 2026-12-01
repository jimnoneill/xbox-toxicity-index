# Case-study rerun after the check against X

The case-study analyses rerun on the archives cleaned by scripts/v7/compliance_04_build_lee_v3.py: 56,678 posts from the personal account and 3,552 from the official account (DATA_COMPLIANCE.md describes the check).

| File | Purpose |
|---|---|
| `setup_shadow.py` | Builds an isolated copy of the pipeline root on the analysis server whose case-study inputs are the cleaned archives. Every directory a script writes to is a copy and everything else is a read-only link, so the original outputs are not touched |
| `run_all.sh` | Runs the case-study stages in order: rhythm descriptors, location scenarios, volume and content contrasts, the January 2025 count models, the annual out-of-sample case, the transfer of the event-content models, and Figure 9 |
| `run_fix.sh` | Reruns the stages that need statsmodels from the second library path |
| `compile_numbers_t6.py` | Compiles the volume, contrast and content results into one file |
| `render_fig9_v3.py` | Draws Figure 9 from the cleaned archives |
| `extract_numbers.py` | Collects every case-study number the manuscript prints, from the original outputs and from the rerun, into one table |

Run order on the analysis server:

```
python setup_shadow.py
./run_all.sh
./run_fix.sh
python extract_numbers.py
```

The outputs stay on the server because the intermediate tables hold post IDs.
