# SPDX-License-Identifier: MIT
"""Simulated KV transfer: the engine's connector contract, on the LP clock.

The pieces are split by what each one may depend on, and this file imports
none of them: importing one loads only what that module imports, so a run's
channel table, which reads `fabric` and `mooncake_store_server`, loads no
engine module.

`transfer` is arithmetic over the link model of `compass.cost.kv_transfer` -- a
NIC the writes share, a prefill stage's serving of its writes -- and imports
nothing from the engine itself.

`handoff` is the parameter blob a producing deployment hands back for the
router to relay, whose field set belongs to the backend it stands in for and
whose endpoint fields belong to a peer that does not exist. It imports nothing
at all.

`connector` implements the engine's connector interface over that price and
that blob, and is what the connector factory builds under the name `compass`.
It times transfers on the LP clock of the runtime installed in the engine. It
imports the engine's connector interface and its factory, and what those pull
in: no tensor library and no device runtime among them, so a price can still
be computed where no driver exists.

`lmcache_server` stands in for the lmcache MP server: its replies and the chunk
index that decides hits. The module itself imports only the standard library;
building one imports lmcache, and torch with it.
"""
