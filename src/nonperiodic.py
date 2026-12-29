"""Nonperiodic graph frequency gate."""
import math
from src.frequency import frequency, benchmark as periodic_benchmark

def energy(p):
    n,m=len(p),len(p[0]); mean=sum(map(sum,p))/(n*m)
    q=[[0.0]*m for _ in range(n)]
    for j in range(n):
        for i in range(m):
            for y,x in ((j+1,i),(j,i+1)):
                if y<n and x<m:
                    d=p[j][i]-p[y][x]; q[j][i]+=d; q[y][x]-=d
    lam=4*(math.cos(math.pi/(2*n))**2+math.cos(math.pi/(2*m))**2)
    return sum(v*v for row in q for v in row)/(lam**2*sum((v-mean)**2 for row in p for v in row)+1e-12)

if __name__=='__main__':
    import json
    print(json.dumps(periodic_benchmark(energy_fn=energy,prefix='nfg'),indent=2))
