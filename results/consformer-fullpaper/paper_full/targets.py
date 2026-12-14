"""Extract the active numeric tables directly from the hash-checked TeX attachment."""
import re
from dispatch import PAPER,PAPER_HASH,sha
from protocol import EXTRA,settings

KEY=['task','size','method','objective','split']
def key(row):return tuple(row[k] for k in KEY)
def label(task,size,method,nll,split):
    return dict(zip(KEY,(task,size,method,'solver' if method=='cpsat' else 'nll' if nll else 'standard',split)))


def targets():
    assert sha(PAPER)==PAPER_HASH
    tex=PAPER.read_text().split(r'\end{document}')[0]
    rows=[]
    for phase in [1,2]:
        body=tex.split(r'\label{tab:results-phase-'+str(phase)+'}')[1].split(r'\end{table}')[0]
        for line in body.splitlines():
            line=line.strip()
            if line.startswith('%') or '&' not in line:continue
            first,*values=line.split('&')
            methods={'CP-SAT':'cpsat','ConsFormer':'original','Dedicated':'dedicated','Product':'product',
                     r'\L{}ukasiewicz':'lukasiewicz',r'G\"odel':'godel'}
            method=next((m for prefix,m in methods.items() if first.startswith(prefix)),None)
            if method is None:continue
            if phase==1:
                pairs=[('sudoku',9)] if len(values)==2 else [('color5',5),('color10',10)]
                cols=[(t,n,'(NLL)' in first,s) for t,n in pairs for s in ('id','ood')]
            else:
                cols=[(t,n,i!=1,'test') for i,(t,n) in enumerate([EXTRA[0]]+list(EXTRA))]
            for cell,(task,size,nll,split) in zip(values,cols,strict=True):
                cleaned=cell.replace(r'\multicolumn{2}{c}','').strip(' \\')
                nums=re.findall(r'[0-9]+(?:\.[0-9]+)?|\.\.\.|-',cleaned)
                assert len(nums) in [1,2],(line,cell)
                value=None if nums[0] in ('...','-') else float(nums[0])
                sd=float(nums[1]) if len(nums)==2 and nums[1]!='...' else None
                flag='shared_solver' if nums[0]=='-' else 'missing_mean' if value is None else 'missing_sd' if nums[-1]=='...' else 'reported'
                if flag=='shared_solver':
                    assert (task,method)==('golfers','cpsat')
                    continue
                rows.append(dict(phase=phase,**label(task,size,method,nll,split),paper_pct=value,paper_sd=sd,paper_status=flag))
    assert len(rows)==len(set(map(key,rows)))==89
    assert {key(r) for r in rows if r['method']!='cpsat'}=={
        key(label(*spec,s)) for phase,group in enumerate(settings()) for spec in group for s in (['test'] if phase else ['id','ood'])}
    return rows
