# Lessons from past Compass tasks

What a simulation task taught that no guide or command says yet. The `compass` skill reads this
file before each task and adds to it after
([Lessons](SKILL.md#lessons-read-before-the-route-written-after-it)).

- A lesson changes what you propose. It gives no permission: the rules of the skills stand, and
  where a guide or the code disagrees with a lesson, they win.
- Each entry has the four fields below, in that order. **Why** says what happened, how often it was
  seen, and, after "Evidence:", where a reader of this repository can check it. A lesson with nothing
  to show here stays in the notebook.
- This repository is public. An entry names no private model's numbers, no colleague's recipe and no
  host. What cannot be said here stays in the user's own notebook.
- A rule that a guide, a skill or a command has taken over leaves this file, or shrinks to a link.

### L1. Idle prefill stages: one stage fewer is worth simulating

- **Routes:** 2, 7
- **When:** the prefill is a pipeline, even its busiest stage is idle much of the time, and the
  bottleneck report does not rule one stage fewer out on a limit of the user's.
- **Do:** once the [candidates](../compass-advice/SKILL.md#candidates-from-the-bottleneck) that change
  only an instance count are simulated, take one stage fewer before one more, also at a width that
  still lacks its memory readings. Check that it still holds the longest prompt's KV. On MiniMax-M3
  a pipeline of 4 sends between stages over HIP IPC and any other width does not (`pp_ipc_enabled`
  in `atom/distributed/pp_ipc.py`): say so when one of the two layouts has 4.
- **Why:** seen once. The best prefill width was 3, which the search did not list then. Two stages held
  too little KV and four left the prefill idle much of the time; an hour-long real run confirmed it.
  Evidence: [#6384](https://github.com/jgong5/ATOM/issues/6384).

### L2. To see which side is worth work, speed up each side once

- **Routes:** 2, 6, 7
- **When:** someone names the limit from a busy share, most often a decode side near 100%.
- **Do:** simulate the point twice more, with `--device-time-factor prefill=0.8` and with
  `decode=0.8`. The side whose factor moves throughput more is the one worth work. Look at the counts
  of instances as well: they can give more than either.
- **Why:** seen once, on DeepSeek-V4.1-Flash 2P1D at 512 clients, its decode ranks 99% busy: decode at
  0.8 gave 3.4% more requests a second and prefill at 0.8 gave 0.5%, while one prefill fewer gave
  14.5% more a GPU. Evidence: [#6501](https://github.com/jgong5/ATOM/issues/6501), and
  [#6498](https://github.com/jgong5/ATOM/issues/6498) for the busy share.

### L3. Fewer instances can win per GPU and lose TTFT: report both

- **Routes:** 2, 7
- **When:** ranking layouts or ratios that use different GPU counts.
- **Do:** give throughput per GPU in use, throughput in total and TTFT p90 side by side, and per whole
  node where a layout leaves a card idle that nothing else will use.
- **Why:** seen once, simulated, on DeepSeek-V4.1-Flash at 512 clients: 2P1D to 1P1D gave 14.5% more
  requests a GPU, 4.6% fewer in total, and TTFT p90 went from 4.9 s to 7.1 s. Evidence:
  [#6501](https://github.com/jgong5/ATOM/issues/6501).
