# Sliding 15-Puzzle Blitz Solver

Exact solver for the 15-puzzle: bucket A* guided by additive pattern
databases (three 5-5-5 partitions, each read on the board and its
transpose; one group blank-aware). Reads boards of 16 integers from
stdin or `/input/*.in`, writes the optimal move count per board.

![Python](https://img.shields.io/badge/python-3.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Exact](https://img.shields.io/badge/solver-exact-orange)
