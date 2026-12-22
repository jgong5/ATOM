"""Apply #5345 and #5344's step-roofline fix to one of #791's DeepSeek-V4.1 trees.

    python3 spike/5372/port_fix.py TREE

TREE is an ATOM checkout from before the move to `compass/` (step roofline in
`atom/compass/backends/step_roofline.py`, the module walk in
`atom/compass/run/modules.py`). The edits are the fix's, in that tree's names
(`moe_rows` for `moe_routed_rows`, `tbo_tokens` for `micro_batch_tokens`):

- a data-parallel prefill replays its decoder on its finishing tail, a dummy
  forward on none, its MoE gathering this rank's tail rows (#5345, `_at`);
- a data-parallel gather without expert parallelism sends each row in the
  method's routed-rows wire with its top-k weights and ids (#5344, `_moe`), the
  walk stating that wire (`modules._moe`).

Each edit must match its anchor exactly once; otherwise nothing is written and
the script exits 1, naming the anchor: the fix does not apply to that tree.
"""

import pathlib
import sys

ROOF = "atom/compass/backends/step_roofline.py"
MODS = "atom/compass/run/modules.py"

EDITS = {
    ROOF: [
        (
            """        grouped = view.tbo_tokens is not None or view.moe_rows is not None
        if not m.replay or view.decode or grouped:
            return view, tokens
        rows = _finishing(view)
        if not rows:
            return None
        tail = min(rows[0].query_tokens, m.replay)
        return BatchView((RequestShape(tail, tail, False),)), tail
""",
            """        if not m.replay or view.decode or view.tbo_tokens is not None:
            return view, tokens
        # A data-parallel dummy forward finishes no prompt, though its view
        # produces output.
        rows = () if view.dp_dummy else _finishing(view)
        if not rows:
            return None
        tail = min(rows[0].query_tokens, m.replay)
        # A data-parallel group's MoE gathers at least this rank's tail rows.
        gathered = tail if view.moe_rows is not None else None
        shape = (RequestShape(tail, tail, False),)
        return BatchView(shape, moe_rows=gathered, moe_tokens=gathered), tail
""",
        ),
        (
            "        gather = allgather(dp, rows * (hidden + experts) * act)\n",
            "        gather = allgather(dp, rows * (hidden * ELEMENT_BYTES[m.wire[0]] + ids))\n",
        ),
    ],
    MODS: [
        (
            "from atom.compass.backends.step_roofline import CONTEXT, UNCLASSIFIED, Module\n",
            "from atom.compass.backends.step_roofline import ACT, CONTEXT, UNCLASSIFIED, Module\n",
        ),
        (
            """        return Module(name, "moe", dims, fmt, ranks if reduces else 1, fused, act=act)
""",
            """        wire = (ACT, ACT)
        if dims[6] > 1:
            # A DP gather sends its rows in the method's routed-rows wire, or
            # as the model made them (`pack_routed_rows`).
            sends = getattr(method, "routed_rows_wire", None)
            gathered = sends.dtype if sends else module.moe_config.in_dtype
            wire = (FORMATS.get(gathered), ACT)
            if not wire[0]:
                return None
        group = ranks if reduces else 1
        return Module(name, "moe", dims, fmt, group, fused, act=act, wire=wire)
""",
        ),
    ],
}


def main(tree: pathlib.Path) -> int:
    out = {}
    for rel, edits in EDITS.items():
        text = (tree / rel).read_text()
        for old, new in edits:
            n = text.count(old)
            if n != 1:
                print(
                    f"port_fix: {rel}: anchor found {n} times:\n{old}", file=sys.stderr
                )
                return 1
            text = text.replace(old, new)
        out[rel] = text
    for rel, text in out.items():
        (tree / rel).write_text(text)
        print(f"port_fix: {rel}: {len(EDITS[rel])} edits")
    return 0


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1])))
