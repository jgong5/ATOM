# Remedies as measured (jgong5/ATOM#5151, #5152, #5153)

Each patch applies to ffdc08802. The PR's Evidence lists every run with the remedies it carries.

| remedy | change | how it was applied |
|---|---|---|
| R1 | one BLAS thread a simulated runner | `R1_one_blas_thread.patch` |
| R2 | a token-ids store warm from an earlier run over the same traces | `ATOM_COMPASS_TOKEN_IDS=<copy of the HEAD run's sim/token_ids>` |
| R3 | the metrics reader parses only what a file appended | `R3_incremental_metrics.patch` |
| R4 | the fast paths under uvicorn 0.58.0 | `R4_R6_fe_fastpaths.patch` (its `CHECKED`) |
| R5 | rare full collections | `cells/DPA4g.sh` (`compass run --rare-full-gc`) |
| R6 | lean memory streams and the middleware relay | `R4_R6_fe_fastpaths.patch` |
| R7 | the API server's own CA calls in process | `R7_here_connection.patch` |
| R7 | generation-0 threshold 10,000 | `ATOM_GC_THRESHOLD=10000,10,1000000` |
| R7 | 1 ms switch interval | `COMPASS_SWITCH_INTERVAL_S=0.001`, read in `fe_fastpaths.install` (below) |
| R8 | a released request unread holds the idle point on the turn path too | `R8_unread_holds.patch` |
| R9 | 8P16D with early handoff off, as r8 ran | `cells/8P16Dne.sh` |

The switch interval, as measured (spike only), at the end of `fe_fastpaths.install`:

```python
    import os as _os, sys as _sys
    if _s := _os.environ.get("COMPASS_SWITCH_INTERVAL_S"):
        _sys.setswitchinterval(float(_s))
        logger.info("compass: switch interval %s s", _s)
```
