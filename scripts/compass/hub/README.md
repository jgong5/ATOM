<!-- SPDX-License-Identifier: MIT -->
# The Compass hub pages' data rows

The [Compass hub](https://wuhuikx.github.io/LLM-Booster/compass/) is two static
pages in LLM-Booster, `dashboard/compass/index.html` and `internal.html`. Their
numbers and texts are the pages' data rows: each `const NAME = <JSON>` block of a
page's script. Their source is one JSON file a row, in LLM-Booster
`dashboard/data/compass/<page>.<NAME>.json`, and these scripts write the files
into the pages.

**A data change edits the JSON files, never the page.** `build.py` then writes
them in; a row edited in the page is overwritten by the next build.

`index.EN.json` is data too: it maps each Chinese text of `index.html`'s rows to
its English. It keeps its entries, and a new or reworded Chinese text gets one of
its own. `cmp_lang_1225.js` finds a missing one: its English-mode lines count the
outputs `with Chinese left`, and a `Chinese left in` line names each text.

Every path is an argument. The Python scripts need only the standard library; the
checks ending in `.js` need node 20.

| Script | What |
|---|---|
| `split.py PAGES DATA` | Writes each data row of `PAGES/index.html` and `PAGES/internal.html` to `DATA/<page>.<NAME>.json`. A data row is a `const NAME = ` block whose value is JSON, as `blk.py` reads it. |
| `build.py DATA PAGES` | Writes each file into its row and changes nothing else in the page. A file whose page has no row of its name, or a row with no file, is refused by name. No page is written unless both pages build. |
| `diff_rows.py OLD NEW [--allow PATH ...]` | Compares two directories of row files key by key and prints each changed path, such as `index.DATA.tables.dsb.rows[0][1]`. It fails when a changed path is neither an `--allow` PATH nor under one. |
| `blk.py` | Reads and writes one block, in the serialisation the block already has. It refuses to write a block that no serialisation reproduces byte for byte. |
| `hubv2_harness_1225.js`, `hubv2_harness.js`, `cmp_lang_1225.js`, `check_v2_equal.py` | Perry's checks, as delivered: each file's header says what it checks and how to run it. `hubv2_harness_1225.js` is `hubv2_harness.js` with the page opened in Chinese, the language its checks read. `cmp_lang_1225.js` loads `hubv2_harness.js` from its own directory. |

`blk.py` and the checks are committed byte-identical to Perry's delivery, so a
later delivery diffs cleanly against them.

## An update

From the root of an LLM-Booster checkout, with `H` this directory:

```bash
cp -r dashboard/data/compass /tmp/rows_before
# edit the JSON files under dashboard/data/compass/
python3 $H/diff_rows.py /tmp/rows_before dashboard/data/compass --allow index.DATA.asof 'index.CURVES.configs[3]'
python3 $H/build.py dashboard/data/compass dashboard/compass
node $H/hubv2_harness_1225.js user dashboard/compass/index.html
node $H/hubv2_harness_1225.js internal dashboard/compass/internal.html
mkdir -p /tmp/lang && node $H/cmp_lang_1225.js zh/index.html dashboard/compass/index.html /tmp/lang
```

Run each check on the page before the update too: a FAIL line the page before
the update does not print is the update's. `zh/index.html` is the last
`index.html` before the page took English (LLM-Booster `5862046d97`), the
Chinese-only page `cmp_lang_1225.js` takes first. After an update its Chinese-mode
lines differ from that page by the update's own changes; its English-mode lines
are the ones that find a text missing from `EN`.

## The switch to the files

Once, on the pages as they were last edited by hand:

```bash
python3 $H/split.py dashboard/compass dashboard/data/compass
python3 $H/build.py dashboard/data/compass dashboard/compass
```

`build.py` gives `index.html` back byte for byte. `internal.html`'s `DATA` row was
edited by hand in a form `blk.py` cannot reproduce, so it is written once in
`json.dumps`' default form, with the same value; every other byte of the page
stays.

Each check then prints the same on the built pages (`built/`) as on the pages
before the switch (`live/`). The one line that differs is `check_v2_equal.py`'s
byte comparison of `internal.html`'s `DATA`, the row rewritten above; its
deep-equal line still passes:

```bash
for d in live built; do
  node $H/hubv2_harness_1225.js user $d/index.html > $d.user.txt
  node $H/hubv2_harness_1225.js internal $d/internal.html > $d.internal.txt
  python3 $H/check_v2_equal.py $d live/internal.html > $d.v2.txt
  mkdir -p /tmp/lang_$d && node $H/cmp_lang_1225.js zh/index.html $d/index.html /tmp/lang_$d > $d.lang.txt
done
for c in user internal v2 lang; do diff live.$c.txt built.$c.txt; done
```
