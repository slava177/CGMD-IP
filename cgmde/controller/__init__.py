"""Controlled reverse diffusion: the proposal and one decoding attempt.

* :mod:`cgmde.controller.propose` -- denoiser calls (cached, charged), the
  proposal distribution, reveal order / count and incremental block building
  with in-block propagation.
* :mod:`cgmde.controller.decode` -- one controlled decoding attempt (a reverse
  chain) with joint checks, transactional commits, rollback and remasking.

This package re-exports nothing: import the submodules (``from
cgmde.controller.decode import decode_attempt``). Keeping this file free of
imports also means ``import cgmde.controller`` never pulls in ``torch`` (which
:mod:`cgmde.controller.propose` needs).
"""
