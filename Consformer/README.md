# ConsFormer baseline

The baseline comes from [khalil-research/ConsFormer](https://github.com/khalil-research/ConsFormer/tree/1479d0e1c01666d5ed395e0071a367aca536788c),
the implementation of *Self-Supervised Transformers as Iterative Solution Improvers for Constraint Satisfaction*.

Use the [paper runner](../README.md) from the repository root for Sudoku and graph coloring.
It supplies the data split, checkpoint selection and test budgets for the comparison.
The upstream trainer defaults to soft starts and also supports the hard graph control.
