"""Run the actual CPU reference on the Mac with isolated, hash-pinned OR-Tools wheels."""
import hashlib, os, sys, tempfile, zipfile, shutil, subprocess
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent.parent
WHEELS={
 'ortools/9.14.6206':(20231092,'57dfe10844ce8331634d4723040fe249263fd490407346efc314c0bc656849b5'),
 'protobuf/6.31.1':(425604,'6f1227473dc43d44ed644425268eb7c2e488ae245d51c6866d19fe158e207402')}

def run():
    with tempfile.TemporaryDirectory(prefix='paper-ortools-') as temp:
        root=Path(temp)
        print('Using',root,flush=True)
        assert shutil.disk_usage(temp).free>600_000_000
        for pkg,(size,digest) in WHEELS.items():
            meta=requests.get('https://pypi.org/pypi/'+pkg+'/json',timeout=20).json()
            item=next(x for x in meta['urls'] if x['digests']['sha256']==digest)
            assert item['size']==size
            path=root/item['filename']
            resp=requests.get(item['url'],timeout=45)
            resp.raise_for_status()
            assert len(resp.content)==size and hashlib.sha256(resp.content).hexdigest()==digest
            path.write_bytes(resp.content)
            with zipfile.ZipFile(path) as wheel:
                assert sum(m.file_size for m in wheel.infolist())<200_000_000
                wheel.extractall(root)
        fork=ROOT/'receipts/sudoku_satnet_select_5x6/source/fork'
        env=dict(os.environ,PYTHONPATH=f'{root}:{fork}',PYTHONDONTWRITEBYTECODE='1',
                 OMP_NUM_THREADS='1',TMPDIR=temp,XDG_CACHE_HOME=temp,MPLCONFIGDIR=temp)
        (root/'wandb.py').write_text('# No logging on CPU.\n')
        subprocess.run([sys.executable,'-Bu',str(ROOT/'paper_full/cpu_reference.py'),
                        str(ROOT/'receipts/paper_full_v1')],env=env,check=True)
    assert not root.exists()
    print('Cleaned',root)

if __name__=='__main__':run()
