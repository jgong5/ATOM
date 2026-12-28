# Lessons from past Compass tasks

What a simulation task taught that no guide or command says yet. The `compass` skill reads this
file before each task and adds to it after
([Lessons](SKILL.md#lessons-read-before-the-route-written-after-it)).

- A lesson changes what you propose. It gives no permission: the rules of the skills stand, and
  where a guide or the code disagrees with a lesson, they win.
- Each entry has the four fields below, in that order. **Why** says what happened, how often it was
  seen, and where a reader of this repository can check it.
- This repository is public. An entry names no private model's numbers, no colleague's recipe and no
  host. What cannot be said here stays in the user's own notebook.
- A rule that a guide, a skill or a command has taken over leaves this file, or shrinks to a link.

### L1. The best layout can be one the search does not list: look for idle stages

- **Routes:** 2, 7
- **When:** a search has ended, or the recipe's prefill is a pipeline.
- **Do:** read each stage's busy share in the bottleneck report. Where even the busiest prefill stage
  is idle much of the time, simulate one stage fewer, 3, 5, 6 and 7 included, if it still holds the
  longest prompt's KV with room for the others. Work it from a simulation that agrees with its real
  run, and simulate the candidate before any real run:
  [Candidates from the bottleneck](../compass-advice/SKILL.md#candidates-from-the-bottleneck). On
  MiniMax-M3 a pipeline of 4 sends between stages over HIP IPC and any other width does not
  (`pp_ipc_enabled` in `atom/distributed/pp_ipc.py`): say so when one of the two layouts has 4.
- **Why:** seen once. A search's best prefill width was 3. Two stages held too little KV, four left
  the prefill idle much of the time, and the search lists 1, 2, 4 and 8 only
  ([#6384](https://github.com/jgong5/ATOM/issues/6384)); its estimate also called that shape, which
  was stable, unstable ([#6383](https://github.com/jgong5/ATOM/issues/6383)). An hour-long real run
  confirmed it.

### L2. A decode side near 100% busy names no bottleneck

- **Routes:** 2, 6, 7
- **When:** a decode side reads busy nearly all the time, and someone concludes that it is the limit.
- **Do:** read what each part of a turn costs in the bottleneck report. Then simulate the point twice,
  with `--device-time-factor prefill=0.8` and with `decode=0.8`: the side whose factor moves
  throughput is the one worth work.
- **Why:** seen in all nine simulated runs with one decode instance read so far, of MiniMax-M3.1-Flash and
  DeepSeek-V4.1-Flash: 99% to 100% busy. A decode side runs a step whenever it holds a request, one or a hundred.

### L3. A real run's busy share and a simulated one are two quantities

- **Routes:** 4, 7
- **When:** comparing how busy a side is between a real run and its simulation.
- **Do:** compare throughput, TTFT, interactivity and the parts of a turn (`--against REAL`). Compare
  busy shares only within one run, or between two simulations.
- **Why:** seen once, on a DeepSeek-V4.1-Flash P/D run read as 87% busy real against 51% simulated,
  a conclusion since withdrawn. A real step's `d_busy_ns` runs from launch to device end, with its
  idle waits inside; a simulated step's `device_s` is work alone.

### L4. Fewer instances can win per GPU and lose TTFT: report both

- **Routes:** 2, 7
- **When:** ranking layouts or ratios that use different GPU counts.
- **Do:** give throughput per GPU in use, throughput in total and TTFT p90 side by side, and per whole
  node where a layout leaves a card idle that nothing else will use.
- **Why:** seen on DeepSeek-V4.1-Flash at 512 clients, simulated: 2P1D to 1P1D gave 14.5% more
  requests a GPU, 4.6% fewer in total, and TTFT p90 went from 4.9 s to 7.1 s.

### L5. Bring the baseline within its bounds before simulating anything else

- **Routes:** 2, 4, 6
- **When:** a real run of the baseline exists, and its simulation misses a bound on any metric.
- **Do:** stop the other points. Follow one request through every hop, compare each wait with the real
  run's, fix the cause, then simulate the baseline again. Label earlier points as reference only.
- **Why:** seen once. About 30 simulated runs were thrown away before the causes were found, some of them
  because a fix of the baseline changed them. Comparing totals did not find the causes; comparing where
  a request waits did.

### L6. Judge a finished run, over the same window as the real one

- **Routes:** 1, 2, 4
- **When:** quoting an error against a real run, or reading a run that has not ended.
- **Do:** take the same minutes of both runs, the ramp in both or in neither, and compare requests a
  second and input tokens a request before throughput. Give a partial run as "still running", with no
  error.
- **Why:** seen twice. One run's error nearly doubled between its 20th minute and its end. Another
  read as a match only because its window left out the ramp that the real figure held.
