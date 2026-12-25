"""Static flow loss of curved tubes, solved in 3D (OpenFOAM simpleFoam, laminar, incompressible).
Dimensionless: d = 1, U = 1, nu = 1/Re.  Path = list of ("s", length) and ("b", angle_deg, R_over_d, plane_sign).
K = (dp - f_Pois * L) / (rho U^2 / 2), i.e. the EXCESS over a straight laminar tube of the same centre length.
Inlet: developed parabola.  Computed, not measured.
Usage: python3 bend_cfd.py <case_dir> <Re> <spec>   spec e.g. s4,b180:0.8,s12   (R/d after the colon, minus = other way)"""
import os, sys, re, subprocess, json, shutil, time
import numpy as np

os.environ.setdefault('WM_PROJECT_DIR','/usr/share/openfoam')

def path(spec, dsb=8.0):
    P=[np.zeros(3)]; T=[np.array([1.,0,0])]; N=[]; t=T[0]; seg=[]
    n=np.array([0,1.,0]); st=[(P[0],t,n)]; L=0
    for s in spec.split(','):
        if s[0]=='s':
            l=float(s[1:]); k=max(1,int(np.ceil(l/2)))
            for _ in range(k): st.append((st[-1][0]+t*l/k,t,n)); seg.append(max(2,int(round(l/k*5))))
            L+=l
        else:
            ang,R=s[1:].split(':'); R=float(R); sg=np.sign(R); R=abs(R); ang=np.radians(float(ang)); k=int(np.ceil(np.degrees(ang)/dsb)); c=st[-1][0]+n*R*sg; r0=-n*R*sg; t0=t
            for i in range(1,k+1):
                th=ang*i/k; r=r0*np.cos(th)+t0*R*np.sin(th); t=t0*np.cos(th)-r0/R*np.sin(th); nn=-r/R*sg; st.append((c+r,t,nn)); seg.append(max(1,int(round(R*ang/k*9))))
            n=nn; L+=R*ang
    return st,seg,L

def write(case,Re,spec,nc=10,nr=7,it=1500,keep=0,rad=None):
    shutil.rmtree(case,ignore_errors=True); [os.makedirs(f'{case}/{d}') for d in ('0','system','constant')]
    st,seg,L=path(spec) if isinstance(spec,str) else spec; z=np.array([0,0,1.]); v=[]; e=[]; b=[]; a45=[np.pi/4+i*np.pi/2 for i in range(4)]
    sc=np.r_[0,np.cumsum([np.linalg.norm(st[i+1][0]-st[i][0]) for i in range(len(st)-1)])]; sc/=sc[-1]; f=np.ones(len(st)) if rad is None else rad(sc)
    for k,(c,t,n) in enumerate(st):
        z=np.cross(t,n)
        for rr in (.26,.5):
            for a in a45: v.append(c+f[k]*rr*(np.cos(a)*n+np.sin(a)*z))
        for i in range(4):
            m=c+f[k]*.5*(np.cos(a45[i]+np.pi/4)*n+np.sin(a45[i]+np.pi/4)*z); e.append(f"arc {8*k+4+i} {8*k+4+(i+1)%4} ({m[0]} {m[1]} {m[2]})")
            m=c+f[k]*.215*(np.cos(a45[i]+np.pi/4)*n+np.sin(a45[i]+np.pi/4)*z); e.append(f"arc {8*k+i} {8*k+(i+1)%4} ({m[0]} {m[1]} {m[2]})")
    wall=[]
    for k,ns in enumerate(seg):
        o=8*k; q=o+8; b.append(f"hex ({o} {o+1} {o+2} {o+3} {q} {q+1} {q+2} {q+3}) ({nc} {nc} {ns}) simpleGrading (1 1 1)")
        for i in range(4):
            j=(i+1)%4; b.append(f"hex ({o+4+i} {o+4+j} {o+j} {o+i} {q+4+i} {q+4+j} {q+j} {q+i}) ({nc} {nr} {ns}) simpleGrading (1 3 1)"); wall.append(f"({o+4+i} {o+4+j} {q+4+j} {q+4+i})")
    def cap(o): return [f"({o} {o+1} {o+2} {o+3})"]+[f"({o+4+i} {o+4+(i+1)%4} {o+(i+1)%4} {o+i})" for i in range(4)]
    H=lambda c,o:"FoamFile{version 2.0;format ascii;class %s;object %s;}\n"%(c,o)
    open(f'{case}/system/blockMeshDict','w').write(H('dictionary','blockMeshDict')+"scale 1;\nvertices ("+"\n".join("(%.8g %.8g %.8g)"%tuple(x) for x in v)+");\nblocks ("+"\n".join(b)+");\nedges ("+"\n".join(e)+");\nboundary (inlet{type patch;faces ("+" ".join(cap(0))+");} outlet{type patch;faces ("+" ".join(cap(8*(len(st)-1)))+");} wall{type wall;faces ("+" ".join(wall)+");});\n")
    open(f'{case}/system/controlDict','w').write(H('dictionary','controlDict')+f"application simpleFoam;startFrom latestTime;startTime 0;stopAt endTime;endTime {it};deltaT 1;writeControl timeStep;writeInterval 50;purgeWrite 6;writeFormat ascii;writePrecision 8;runTimeModifiable false;\n")
    open(f'{case}/system/fvSchemes','w').write(H('dictionary','fvSchemes')+"ddtSchemes{default steadyState;}gradSchemes{default Gauss linear;}divSchemes{default none;div(phi,U) bounded Gauss linearUpwind grad(U);div((nuEff*dev2(T(grad(U))))) Gauss linear;}laplacianSchemes{default Gauss linear corrected;}interpolationSchemes{default linear;}snGradSchemes{default corrected;}\n")
    open(f'{case}/system/fvSolution','w').write(H('dictionary','fvSolution')+"solvers{p{solver GAMG;smoother GaussSeidel;tolerance 1e-8;relTol 0.05;}U{solver smoothSolver;smoother symGaussSeidel;tolerance 1e-9;relTol 0.1;}}SIMPLE{consistent yes;nNonOrthogonalCorrectors 0;residualControl{p 2e-5;U 2e-6;}}relaxationFactors{equations{U 0.85;}}\n")
    open(f'{case}/constant/transportProperties','w').write(H('dictionary','transportProperties')+f"transportModel Newtonian;nu {1/Re:.8g};\n")
    open(f'{case}/constant/turbulenceProperties','w').write(H('dictionary','turbulenceProperties')+"simulationType laminar;\n")
    F=lambda c,o,dim,i,inl,out,w:open(f'{case}/0/{o}','w').write(H(c,o)+f"dimensions {dim};internalField uniform {i};boundaryField{{inlet{{{inl}}}outlet{{{out}}}wall{{{w}}}}}\n")
    F('volScalarField','p','[0 2 -2 0 0 0 0]','0','type zeroGradient;','type fixedValue;value uniform 0;','type zeroGradient;')
    F('volVectorField','U','[0 1 -1 0 0 0 0]','(0 0 0)','type fixedValue;value uniform (1 0 0);','type zeroGradient;','type noSlip;')
    return L

def nums(fn, start=None):
    s=open(fn).read(); s=s[s.index(start) if start else 0:]; m=re.search(r'\n(\d+)\s*\n?\((.*?)\n\)',s,re.S); return m.group(2)

def inlet(case):
    pts=np.array([[float(x) for x in l.strip('()').split()] for l in nums(f'{case}/constant/polyMesh/points').strip().split('\n')])
    b=open(f'{case}/constant/polyMesh/boundary').read(); b=b[b.index('inlet'):]; n=int(re.search(r'nFaces\s+(\d+)',b).group(1)); f0=int(re.search(r'startFace\s+(\d+)',b).group(1))
    fc=nums(f'{case}/constant/polyMesh/faces').strip().split('\n')[f0:f0+n]; fc=[[int(x) for x in l[l.index('(')+1:-1].split()] for l in fc]
    q=pts[np.array(fc)]; A=.5*np.linalg.norm(np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1]),axis=1)
    own=np.array(nums(f'{case}/constant/polyMesh/owner').split(),int)[f0:f0+n]; return q.mean(1),A,own

def run(case,Re,spec,**k):
    t0=time.time(); L=write(case,Re,spec,**k); r=lambda c:subprocess.run(c,shell=True,cwd=case,capture_output=True,text=True)
    k.pop('rad',None); r('blockMesh > log.mesh 2>&1'); C,Ar,own=inlet(case)
    u=2*np.maximum(0,1-4*(C[:,1]**2+C[:,2]**2)); u*=np.pi/4/np.sum(u*Ar); U=open(f'{case}/0/U').read()
    open(f'{case}/0/U','w').write(U.replace('value uniform (1 0 0)','value nonuniform List<vector> %d(%s)'%(len(u),' '.join('(%.6g 0 0)'%x for x in u))))
    r('simpleFoam > log.run 2>&1'); ts=sorted((d for d in os.listdir(case) if d.isdigit() and d!='0'),key=int); ps=[]
    for t in ts: p=np.array(nums(f'{case}/{t}/p','internalField').split(),float); ps.append(np.sum(p[own]*Ar)/Ar.sum())
    t=ps[len(ps)//2:]; o=dict(spec=spec if isinstance(spec,str) else 'path',Re=Re,L=L,iters=int(ts[-1]),dp=float(np.mean(t)),dp_osc=float(np.ptp(t)),K=float(np.mean(t)/.5-64/Re*L),sec=round(time.time()-t0)); print(json.dumps(o),flush=True); shutil.rmtree(case) if k.get('keep',0)==0 else None; return o

if __name__=='__main__': run(sys.argv[1],float(sys.argv[2]),sys.argv[3],**{k:int(v) for k,v in (a.split('=') for a in sys.argv[4:])})
