"""Independent feasibility controls, with no trained weights or generating witnesses."""
import json
from pathlib import Path
import numpy as np
from problems import SIZES, make_split, fingerprint

def queen_complete(puzzle):
    n=len(puzzle)
    allowed=[(1<<n)-1 if v<0 else 1<<int(v) for v in puzzle]
    def search(r,cols,left,right):
        if r==n:return ()
        available=allowed[r] & ~(cols|left|right)
        while available:
            bit=available & -available
            available^=bit
            tail=search(r+1,cols|bit,(left|bit)<<1,(right|bit)>>1)
            if tail is not None:return (bit.bit_length()-1,)+tail
    q=search(0,0,0,0)
    if q is None:return False
    return (len(set(q))==n and len({r+c for r,c in enumerate(q)})==n
            and len({r-c for r,c in enumerate(q)})==n and all(v<0 or v==q[i] for i,v in enumerate(puzzle)))

def lights_complete(puzzle):
    n=SIZES["lights"];size=n*n
    coords=[divmod(i,n) for i in range(size)]
    matrix=np.array([[abs(r-y)+abs(c-x)<=1 for y,x in coords] for r,c in coords],np.uint8)
    aug=np.column_stack((matrix,puzzle)).astype(np.uint8)
    pivot=[]
    for col in range(size):
        row=len(pivot)
        possible=np.flatnonzero(aug[row:,col])
        if not len(possible):continue
        j=row+possible[0]
        aug[[row,j]]=aug[[j,row]]
        eliminate=aug[:,col].astype(bool)
        eliminate[row]=False
        aug[eliminate]^=aug[row]
        pivot.append(col)
    if aug[len(pivot):,-1].any():return False
    answer=np.zeros(size,np.uint8)
    answer[pivot]=aug[:len(pivot),-1]
    return np.array_equal((matrix@answer)%2,puzzle)

def control():
    record={}
    for task,solve in (("queens",queen_complete),("lights",lights_complete)):
        x=make_split(task,"test")[0].numpy()
        count=sum(int(solve(row)) for row in x)
        assert count==len(x)
        record[task]=dict(solved=count,total=len(x),test_sha256=fingerprint(x))
    return record

if __name__=="__main__":
    print(json.dumps(control(),indent=2))
