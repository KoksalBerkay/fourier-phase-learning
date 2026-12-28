"""Deterministic cubic pushforward/crossover numerical checks; no ML."""
import hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
import check_phase as p
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'crossover_checks.json';CAP=300.;B=2*np.pi*np.pi/3
C=(-16.,-4.,-1.,0.,1.,4.,16.);LSET=(64,256,1024);ORD=(48,96)
FIXED_SHA='802f9041a8fe45187249f429ef59270daadbabf2f6b11a5113258cd520541dbb'
def fold(c):
 a=np.sqrt(c/(3*B));return a,(2*c/3)*a
def cubic_density(c,anchors,offsets):
 a=np.asarray(anchors,dtype=float);o=np.asarray(offsets,dtype=float);v=a+o
 assert np.min(v)>0
 if c==0:
  s=np.cbrt(v/B);return 1/(3*B*s*s),float(np.max(np.abs(B*s*s*s-v)))
 lo=np.zeros_like(v) if c<0 else np.full_like(v,np.sqrt(c/B));hi=lo+np.cbrt(v/B)
 for _ in range(65):
  s=(lo+hi)/2;y=B*s*s*s-c*s;go=y<v;lo=np.where(go,s,lo);hi=np.where(go,hi,s)
 s=(lo+hi)/2;g=1/(3*B*s*s-c);err=float(np.max(np.abs(B*s*s*s-c*s-v)))
 if c>0:
  ac,vf=fold(c);d=(a-vf)+o;m=d<0
  x=d[m]
  if len(x):
   for h0,h1,inc in ((-np.sqrt(c/B)+ac,0.,True),(0.,ac,False)):
    l=np.full_like(x,h0);r=np.full_like(x,h1)
    for _ in range(65):
     h=(l+r)/2;y=B*h*h*(h-3*ac);go=y<x if inc else y>x;l=np.where(go,h,l);r=np.where(go,r,h)
    h=(l+r)/2;der=np.abs(3*B*h*(h-2*ac));assert np.min(der)>0
    g[m]+=1/der;err=max(err,float(np.max(np.abs(B*h*h*(h-3*ac)-x))))
 assert np.min(g)>0 and np.all(np.isfinite(g))
 return g,err
def cubic_nodes(c,n):
 x,w=leggauss(n);cuts=[0.];vf=fold(c)[1] if c>0 else None
 if vf is not None:cuts.append(vf)
 top=max(1.,2*abs(c)**1.5/np.sqrt(B),0. if vf is None else vf+1.);cuts.append(top)
 A=[];O=[];W=[]
 for lo,hi in zip(cuts[:-1],cuts[1:]):
  half=(hi-lo)/2;power=3 if c==0 else 2
  for a,sign in ((lo,1),(hi,-1)):
   for p0,p1 in zip((0,1/16,1/4),(1/16,1/4,1)):
    t=p0+(p1-p0)*(x+1)/2;dt=w*(p1-p0)/2;A.extend(np.full_like(t,a));O.extend(sign*half*t**power);W.extend(dt*power*half*t**(power-1))
 for p0,p1 in zip((0,1/4,3/4),(1/4,3/4,1)):
  t=p0+(p1-p0)*(x+1)/2;dt=w*(p1-p0)/2;A.extend(np.full_like(t,top));O.extend((t/(1-t))**3);W.extend(dt*3*t*t/(1-t)**4)
 return np.array(A),np.array(O),np.array(W),cuts
def cubic(c):
 rr=[]
 for n in ORD:
  a,o,w,cuts=cubic_nodes(c,n);g,res=cubic_density(c,a,o);d=g*g*p.small(g);rev=g*g*p.small(g,True);H=(g/(1+np.sqrt(1+g)))**2;V=(1+g)*np.log1p(g)**2
  rr.append({'order':n,'points':len(g),'D':float(2*np.dot(w,d)),'D_rev':float(2*np.dot(w,rev)),'H2':float(2*np.dot(w,H)),'V':float(2*np.dot(w,V)), 'max_absolute_inverse_residual':res,'finite_cuts':cuts})
 z=rr[-1];rel={k:abs(z[k]-rr[0][k])/max(abs(z[k]),1e-300) for k in ('D','D_rev','H2','V')};ret={'c':c,'orders':rr,'relative_order_error':rel,'numerically_resolved':max(rel.values())<=2e-3}
 if c==0:
  tar={'D':2*np.sqrt(2)/3,'D_rev':np.sqrt(2)/3,'H2':2*np.sqrt(2)/(3*np.pi),'V':(2+4*np.log(2))*2*np.sqrt(2)/3};ret['explicit_c0']={k:z[k]/tar[k] for k in tar}
 if abs(c) in (16,64):
  a0={'D':.5,'D_rev':.5,'H2':.25,'V':1.};tar={k:v/(np.sqrt(2)*np.sqrt(abs(c))) if c<0 else 4*v*np.log(c)/(np.pi*np.sqrt(2)*np.sqrt(c)) for k,v in a0.items()};ret['iterated_large_c_diagnostic_ratio']={k:z[k]/tar[k] for k in tar}
 return ret
def moving(c,L,reference):
 e=1+c/L;rr=[]
 for n in ORD:
  p.ROOT_RESID[:]=[0.,0.];a,o,w,cuts=p.nodes(L,e,n);q=p.eval_density(L,e,a,o);m=p.moments(q,w,a+o,L,e);m.update(order=n,quadrature_points=len(q),max_inverse_residual_radians=p.ROOT_RESID[0],max_relative_inverse_residual=p.ROOT_RESID[1]);rr.append(m)
 z=rr[-1];rel={k:abs(z[k]-rr[0][k])/max(abs(z[k]),1e-300) for k in ('D','D_rev','H2','V')};err=max(abs(z['mass']-1),*(max(abs(v['numerical_real']-v['Bessel']),abs(v['numerical_imag'])) for v in z['harmonics']))
 cr=reference['orders'][-1];scaled={k:z[k]*np.sqrt(L) for k in ('D','D_rev','H2','V')}
 return {'c':c,'L':L,'eps':e,'orders':rr,'cuts':cuts,'scaled':scaled,'ratio_to_cubic':{k:v/cr[k] for k,v in scaled.items()},'cubic_resolved':reference['numerically_resolved'],'relative_order_error':rel,'max_mass_or_harmonic_error':err,'numerically_resolved':err<=2e-6 and rel['D']<=2e-3 and rel['V']<=2e-3}
def main():
 assert hashlib.sha256((ROOT/'check_phase.py').read_bytes()).hexdigest()==FIXED_SHA and not OUT.exists()
 start=time.perf_counter();record={'versions':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__},'fixed_source_sha256':FIXED_SHA,'cubic':[],'moving':[],'complete':False,'CU':0,'cap':CAP};cache={}
 def save():record['seconds']=time.perf_counter()-start;OUT.write_text(json.dumps(p.clean(record),indent=2,sort_keys=True,allow_nan=False)+'\n')
 def check(name):
  if time.perf_counter()-start>=CAP:record.update(resource_cap=True,next_row=name);save();raise SystemExit(0)
 def add(key,row):record[key].append(row);save();print(key,{k:row[k] for k in ('L','c','eps','numerically_resolved') if k in row},flush=True)
 for c in C+(-64.,64.):
  check(('cubic',c));v=cubic(c);cache[c]=v;add('cubic',v)
 for L in LSET+(4096,):
  for c in (C if L!=4096 else (-4.,0.,4.)):
   check(('moving',c,L));add('moving',moving(c,L,cache[c]))
 record.update(complete=True,resource_cap=False);save()
if __name__=='__main__':main()
