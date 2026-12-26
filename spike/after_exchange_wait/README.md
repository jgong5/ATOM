# What slows a DeepSeek-V4.1 prefill's kernels after a DP exchange's wait (#5983)

A spike; never landed. The scripts are as they ran, on one MI355X card (mi355-gpu-45 card 0), 2026-12-26.

**Answer: the core clock.** While a rank idles at an exchange the card's power falls. When the next kernels start, the core clock drops under its steady value and takes up to 16 ms to come back.

| script | what it does | output |
|---|---|---|
| `leaf.py` | One leaf behind a 1 ms wait, for four things the card may do in the wait. How long the slowdown lasts, and how it grows with the wait. | `out/leaf.txt` |
| `whole_pass.py` | The whole pass with a wait after every layer's experts, less the waits alone. The named result. | `out/whole_pass.txt` |
| `power.py` | The same pass, the card's own clock and power sensor every 0.5 ms, tied to the pass by marks in the stream. | `out/power.txt` |
| `unit_clock.py` | The same pass, each compute unit's own cycle counter over the constant 100 MHz clock, before and after every wait and every leaf over 1 ms. | `out/unit_clock.txt` |

The four waits have one length and differ only in what the card does until the constant clock runs out:

- `idle`: one wave spins, every other compute unit idles. This is the exchange's wait.
- `cores`: every unit runs arithmetic in its registers.
- `l2`: every unit reads a buffer that fits L2.
- `hbm`: every unit reads past L2 and the last-level cache.

They import `fronts.py` and `probes.py` of #5880's spike, whose graph runner replays a store's `op_graph` in order.

A trap met on the way: `clock()` counts cycles of the compute unit that reads it. Counters of two units differ by billions of cycles, so an interval's clock can only be read on one unit at both ends. `unit_clock.py` starts 2,048 one-thread groups a mark, which reach all 256 units.
