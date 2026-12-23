"""E38b: how close the second-order bounds come to the error of a Dicke state, for several numbers of qubits

Continuous time: L = D_c, dH = kappa S^x, rho_0 = Dicke state of spin N/2 and magnetization M (0 or 1/2), O = leakage out of
its magnetization sector. Printed: error / bound of Theorem 1 of the paper, against
r_N = [N(N + 2) - 4 M^2]/(2 N^2), at two values of kappa, without dephasing and with gamma_c = 0.7.
Discrete time: rotation exp(-i kappa S^x) after each of 12 trivial steps and dephasing of variance v between them, error /
bound of the theorem for native steps, v = 0, 0.8, 3 and infinity.
The symmetric subspace (spin N/2) is enough, because S^x, S^z and the state live in it.
Run: python e38b_dicke_tightness.py (seconds; prints only).
"""

import numpy as np
import scipy.linalg as sl

def spin(J):
    m=np.arange(J,-J-1,-1); d=len(m); Sz=np.diag(m); Sp=np.zeros((d,d))
    for i in range(1,d): Sp[i-1,i]=np.sqrt(J*(J+1)-m[i]*(m[i]+1))
    return Sz,(Sp+Sp.T)/2,m
phi=lambda a,t: t*t/2 if a==0 else t/a-(1-np.exp(-a*t))/a**2
eta=lambda u: 1.0 if u==0 else min(1.0,4/np.pi*np.exp(-u/2)) if np.isfinite(u) else 0.0
for N in (1,2,3,4,6,9):
    J=N/2; Sz,Sx,m=spin(J); M=0.0 if N%2==0 else 0.5
    i0=int(np.argmin(abs(m-M))); d=len(m)
    rho=np.zeros((d,d)); rho[i0,i0]=1; r=(N*(N+2)-4*M*M)/(2*N*N)
    q=m[:,None]-m[None,:]
    out=[]
    for kap in (0.02,0.01):
        for gc,t in ((0.0,1.0),(0.7,2.5)):
            I=np.eye(d); H=kap*Sx
            Lv=-1j*(np.kron(H,I)-np.kron(I,H.T))+np.diag((-2*gc*q**2).reshape(-1))
            x=(sl.expm(t*Lv)@rho.reshape(-1).astype(complex)).reshape(d,d)
            leak=1-np.real(x[i0,i0]); bound=0.5*kap**2*N**2*phi(2*gc,t)
            out.append(leak/bound)
    disc=[]
    kap=0.01; R=sl.expm(-1j*kap*Sx)
    for v in (0.0,0.8,3.0,np.inf):
        n=12; x=rho.astype(complex); D=np.where(q==0,1.0,0.0) if np.isinf(v) else np.exp(-v*q**2/2)
        for _ in range(n): x=D*(R@x@R.conj().T)
        leak=1-np.real(x[i0,i0]); Rn=sum((n-k)*eta(k*v if k*v>0 else 0.0) for k in range(1,n))
        disc.append(leak/(0.5*(N*kap)**2*(n/2+Rn)))
    print(N,"r_N",round(r,4),"continuous",np.round(out,4),"discrete",np.round(disc,4))
