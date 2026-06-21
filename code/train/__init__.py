"""Training entrypoints for the four GoEmotions uncertainty methods.

Each variant exposes its own ``python -m python.train.<module>`` CLI for
reproducing the corresponding experiment:

- :mod:`python.train.train_B0`      -- frozen RoBERTa + linear head (B0).
- :mod:`python.train.train_B1`      -- MC-Dropout on the linear head (B1).
- :mod:`python.train.train_B2`      -- Deep ensemble of M linear heads (B2).
- :mod:`python.train.train_proposed`-- Cyclical SG-MCMC over the head.
- :mod:`python.train.active_learning` -- BALD / entropy / random AL driver.

Submodule files are intentionally NOT collapsed into a single module so
that the CLI surface and per-method import paths used by the tests
(e.g. ``from python.train.train_B0 import compute_loss``) remain stable.
"""
