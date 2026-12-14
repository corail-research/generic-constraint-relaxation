"""Independent remote verification of the immutable model release, without training new weights."""
from dispatch import *
if __name__=='__main__':
    source=TOP/'neural'/'source'
    rec=TOP/'validation2'
    failed=read(TOP/'validation'/'validation_observation.json')
    assert failed['state']=='FAILED' and failed['job_id']=='39517c69-7876-4bc3-a106-a68709b75f53'
    with lock(rec):
        files=[source/f for f in ('neural.py','phase1.py','phase2.py','problems.py','protocol.py','phase2_cpsat.json')]
        files.extend(['confirm.py',TOP/'globals.json'])
        prepare('validation2',files,'confirm.py',dict(training_bundle=sha(source.parent/'release.tar.gz'),checks=31,replaces=failed['job_id'],reason='Pinned CPMpy Model.solveAll returns (count, user_vars). Unpack count for verification.'))
        upload(rec)
        submit(rec,'validation',31,5400,True)
