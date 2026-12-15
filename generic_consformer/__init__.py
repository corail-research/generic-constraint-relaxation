"""
Generic differentiable constraint relaxation for a self-supervised neural CSP solver (ConsFormer architecture).

    solver.py     CPM_consformer: training and solving of cpmpy models
    pipeline.py   train / validate / solve_cp, as used by the run scripts
    instance.py   a cpmpy model as tensors (decomposition, synthetic variables)
    decompose.py  decomposition of the global constraints
    model/        the network, the relaxed losses and the trainer
    constants.py  internal settings (not hyperparameters)
"""
