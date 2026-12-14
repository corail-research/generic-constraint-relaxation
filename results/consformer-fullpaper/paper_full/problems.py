"""Paper experiment 2. Keep the original generator's free-variable filter and seeds."""
import hashlib
from itertools import count
import numpy as np
from cpmpy.consformer.examples.prob010_social_golfers import social_golfers
from cpmpy.consformer.examples.other_examples import (
    all_interval, magic_sequence_count, nonogram, minesweeper, _has_free_variable)

CASES = [('golfers',3), ('magic',4), ('magic',7), ('interval',3), ('interval',4),
         ('nonogram',3), ('nonogram',4), ('nonogram',5), ('minesweeper',4),
         ('minesweeper',5), ('minesweeper',6)]
GRIDS = ('nonogram','minesweeper')


def stream(name,n,split,number):
    assert (name,n) in CASES and split in ('train','test')
    test = int(split=='test')
    if name not in GRIDS:
        build = {'golfers':lambda n:social_golfers(n,n,n), 'magic':magic_sequence_count.get_model,
                 'interval':all_interval.get_model}[name]
        for _ in range(number):
            yield build(n), f'{name}:{n}'.encode()
        return
    rng = np.random.default_rng(test)
    accepted = 0
    for i in range(100*number):
        if name=='nonogram':
            clues = nonogram.random_rules(n,0.5,rng)
            model = nonogram.get_model(*clues)
            key = repr(clues).encode()
        else:
            game = minesweeper.generate_games(n,0.2,1,0.6,2*i+test)[0]
            model = minesweeper.get_model(game)
            key = game.astype('i1').tobytes()
        if _has_free_variable(model):
            yield model,key
            accepted += 1
            if accepted == number:
                return
    raise RuntimeError('Insufficient puzzles with a free variable')


def key_digest(key):
    return hashlib.sha256(key).digest()
