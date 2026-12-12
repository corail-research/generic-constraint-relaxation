"""Generate the additional training instances once on persistent EAI storage."""
from pathlib import Path
import os
from boards import build, load_training
from expmon.reporter import atomic_json, report_metrics

root = Path(os.environ['EXPERIMENT_RUN_ROOT'])
inputs = build(root)
load_training(root, inputs)
atomic_json(root / 'results.json', dict(verified=True, inputs=inputs))
report_metrics(dict(arms_completed=1, training_boards=inputs['train_count']), stage='verified_inputs')
