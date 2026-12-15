# SPDX-License-Identifier: MIT
"""A simulated server of more than one front-end process refuses, by name.

ATOM's ``--api-server-count N`` hands the HTTP port to N front-end worker
processes, which a simulated run cannot put on its clock: on the 455 recipe's
Kimi-K3 decode (``--api-server-count 4``) the relayed request reached a
worker, which refused its prompt ids by reference (400), and the frontend LP
waited for the relay it was released on (wuhuikx/LLM-Booster#953 item 2,
scenario 4). The check, which passed it without a word, now refuses it as a
simulated server does, before anything starts.
"""

import pytest

from atom.compass.drive import run as drive_run
from atom.compass.drive import serve


@pytest.mark.parametrize(
    "args",
    [
        ["--api-server-count", "4"],
        ["--api_server_count=2"],
        ["--model", "m", "--api-server-count=8", "--max-num-seqs", "64"],
    ],
)
def test_more_than_one_front_end_process_refuses(args):
    with pytest.raises(serve.ServeError, match="--api-server-count [248] is among"):
        serve.refuse_frontend_workers(args)


@pytest.mark.parametrize("args", [[], ["--api-server-count", "1"], ["--model", "m"]])
def test_one_front_end_process_passes(args):
    serve.refuse_frontend_workers(args)


@pytest.mark.parametrize("check", [["--check", "decode"], ["--check"]])
def test_the_check_refuses_it_before_reading_anything(check, tmp_path):
    flags = ["--step-roofline", "--device", "mi455x-b0", "--ptl", "disabled"]
    flags += ["--store", str(tmp_path)]
    with pytest.raises(serve.ServeError, match="--api-server-count 4 is among"):
        drive_run.main(
            [*flags, *check, "--", "--model", "m", "--api-server-count", "4"]
        )


def test_a_simulated_server_refuses_it_before_it_starts(tmp_path):
    with pytest.raises(serve.ServeError, match="--api-server-count 4 is among"):
        serve.serve(["--model", "m", "--api-server-count", "4"], tmp_path, run={})
