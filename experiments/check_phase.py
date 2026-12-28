"""Deterministic independent numerical phase-law check; no learning or external data."""
import json, math, sys, time
from pathlib import Path
import numpy as np
import scipy
import mpmath as mp
from scipy import special, fft, optimize
from numpy.polynomial.legendre import leggauss
ROOT=Path(__file__).resolve().parent
CAP=300.;PI=np.pi
OUT=ROOT/'phase_checks.json'
EPS_SUB=(.5,.9,.99);LS_SUB=(16,64,256,1024)
LS=(16,64,256,1024,4096);EPS_FOLD=(1.1,1.5,2.5);ORD=(24,48)
ROOT_RESID=[0.0,0.0]
def clean(v):
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [clean(x) for x in v]
 if isinstance(v,np.ndarray):return clean(v.tolist())
 if isinstance(v,np.integer):return int(v)
 if isinstance(v,(float,np.floating)):return float(v) if math.isfinite(float(v)) else None
 return v
def save(v):OUT.write_text(json.dumps(clean(v),indent=2,sort_keys=True,allow_nan=False)+'\n')
def timer():return time.perf_counter()
def bcoef(L,e,h=1):return float(special.jv(L*h,L*h*e))
def small(h,reverse=False):
 # entropy integrand divided by h²; expansion stable at h=0.
 h=np.array(h,dtype=np.float64);out=np.empty_like(h);m=np.abs(h)<1e-3
 c=np.zeros_like(h[m]);x=h[m]
 for k in range(10,1,-1):c=c*x+(-1.)**k/(k if reverse else k*(k-1))
 out[m]=c
 d=h[~m];out[~m]=((-np.log1p(d)+d) if reverse else ((1+d)*np.log1p(d)-d))/(d*d)
 return out
def moments(q,w,u,L,e):
 assert np.all(q>0)&np.all(np.isfinite(q))
 d=q-1;log=np.log(q);D=float(np.dot(w,d*d*small(d)));R=float(np.dot(w,d*d*small(d,True)))
 H=float(np.dot(w,(d/(np.sqrt(q)+1))**2));V=float(np.dot(w,q*log*log)-D*D)
 return {'mass':float(np.dot(w,q)),'D':D,'D_rev':R,'H2':H,'V':V,
         'M3':float(np.dot(w,q*np.abs(log-D)**3)),
         'harmonics':[{'h':k,'numerical_real':float(np.dot(w,q*np.cos(2*PI*k*u))),
           'numerical_imag':float(np.dot(w,q*np.sin(2*PI*k*u))),'Bessel':bcoef(L,e,k)} for k in (1,2,3)]}
def ratios(o,e,L):
 D=o['D'];r={'V_over_D':o['V']/D,'H2_over_D':o['H2']/D,'reverse_over_D':o['D_rev']/D,'M3_over_D':o['M3']/D}
 if e==1:r.update(D_scaled=D*np.sqrt(L),D_target=2*np.sqrt(2)/3,H2_scaled=o['H2']*np.sqrt(L),H2_target=2*np.sqrt(2)/(3*PI),V_over_D_target=2+4*np.log(2),H2_over_D_target=1/PI,reverse_over_D_target=.5)
 elif e>1:r.update(D_scaled=D*L/np.log(L),D_target=1/(PI*np.sqrt(e*e-1)),H2_scaled=o['H2']*L/np.log(L),H2_target=1/(2*PI*np.sqrt(e*e-1)),V_over_D_target=2.,H2_over_D_target=.5,reverse_over_D_target=1.)
 else:r.update(V_over_D_target=2.,H2_over_D_target=.5,reverse_over_D_target=1.)
 return r
def bessel_check(L,e):
 I=float(np.arccosh(1/e)-np.sqrt(1-e*e));c=bcoef(L,e)
 with mp.workdps(80):
  cref=mp.besselj(L,mp.mpf(float(e))*L);clog=float(mp.log(abs(cref)));cdiff=float(abs(mp.mpf(c)/cref-1)) if cref!=0 else None
 if c==0 or not np.isfinite(c):return {'status':'coefficient_underflow','L':L,'eps':e,'rate_I':I,'mp_log_first_Bessel':clog,'relative_float_mp_first':cdiff}
 logtail=math.log(1e-13)+math.log(abs(c))+math.log(-math.expm1(-L*I))
 K=max(1,int(math.ceil(-logtail/(L*I)-1)))
 if K>4096:return {'status':'harmonic_cap','L':L,'eps':e,'K':K}
 k=np.arange(1,K+1);cc=special.jv(k*L,k*L*e)/c
 # Cubic and higher terms evaluated in scaled units; even if c² underflows logD remains available.
 ret=[]
 for fac in (8,16):
  sz=1<<(int(math.ceil(np.log2(fac*(K+1)))))
  f=np.zeros(sz//2+1,dtype=np.complex128);f[1:K+1]=sz*cc
  z=fft.irfft(f,n=sz);d=c*z
  assert np.min(d)>-1
  Dn=float(np.mean(z*z*small(d)));Rn=float(np.mean(z*z*small(d,True)))
  Hn=float(np.mean((z/(np.sqrt(1+d)+1))**2))
  # stable log(1+d)/c, no divide by tiny c after multiplying/squaring.
  lz=z.copy();nz=d!=0;lz[nz]=z[nz]*(np.log1p(d[nz])/d[nz])
  Vn=float(np.mean((1+d)*lz*lz)-c*c*Dn*Dn)
  logD=2*math.log(abs(c))+math.log(Dn);pred=-2*L*I-math.log(2*PI*L*np.sqrt(1-e*e))
  ret.append({'N':sz,'D_over_first_Bessel_sq':Dn,'logD':logD,'D':math.exp(logD),
              'D_rev_over_D':Rn/Dn,'H2_over_D':Hn/Dn,'V_over_D':Vn/Dn,
              'D_over_Debye':math.exp(logD-pred),'log_Debye':float(pred),
              'mass_perturbation_mean':float(np.mean(z))})
 return {'status':'ok','eps':e,'L':L,'K':K,'I':I,'first_Bessel':c,'mp_log_first_Bessel':clog,'relative_float_mp_first':cdiff,'relative_fourier_tail_bound':math.exp(-L*(K+1)*I-math.log(-math.expm1(-L*I))-math.log(abs(c))), 'orders':ret}
def tsin(t):
 t=np.asarray(t);out=t-np.sin(t);m=np.abs(t)<.25
 x=t[m];xx=x*x
 # exact alternating expansion through t^17/17!, sufficient in |t|<.25 for float64.
 out[m]=x*xx*(1/6+xx*(-1/120+xx*(1/5040+xx*(-1/362880+xx*(1/39916800+xx*(-1/6227020800+xx*(1/1307674368000+xx*(-1/355687428096000))))))))
 return out
def residual(calculated,target):
 err=np.abs(calculated-target);ROOT_RESID[0]=max(ROOT_RESID[0],float(np.max(err,initial=0.)))
 ROOT_RESID[1]=max(ROOT_RESID[1],float(np.max(err/np.maximum(np.abs(target),1e-300),initial=0.)))
def base_monotone(L,e,anchors,offsets):
 j=np.arange(L,dtype=np.float64);target=(2*PI/L)*((j[None,:]-L/2)+anchors[:,None]+offsets[:,None])
 z=np.abs(target);lo=np.zeros_like(z);hi=np.full_like(z,PI)
 for _ in range(65):
  t=(lo+hi)*.5;val=(1-e)*t+e*tsin(t);m=val<z
  lo=np.where(m,t,lo);hi=np.where(m,hi,t)
 t=(lo+hi)*.5;residual((1-e)*t+e*tsin(t),z);der=(1-e)+2*e*np.sin(t*.5)**2
 assert np.min(der)>0
 return np.sum(1/der,axis=1)/L
def geometry(L,e):
 el=np.longdouble(e);a=np.arccos(1/el);B=np.sqrt(el*el-1);G=B-a
 # Separate integer and fractional caustic index, carry critical phase as own anchor.
 # L even -> L/2 exact. Longdouble pi from atan avoids float constant cast.
 pil=4*np.arctan(np.longdouble(1));cs=[]
 for gg in (G,-G):
  s=np.longdouble(L)/2+np.longdouble(L)*gg/(2*pil);j=int(np.floor(s));r=float(s-j)
  cs.append((j,r))
 return float(a),float(B),float(G),cs
def branch_density(L,j,anchors,offsets,anchor_index,branchlo,branchhi,signB,dlo,dhi,increasing):
 jc,rc=anchor_index
 delta=(2*PI/L)*((j[None,:]-jc)+(anchors[:,None]-rc)+offsets[:,None])
 m=(delta>dlo)&(delta<dhi);ri=np.where(m)[0];x=delta[m]
 if len(x)==0:return np.zeros(len(anchors))
 lo=np.full_like(x,branchlo);hi=np.full_like(x,branchhi)
 for _ in range(65):
  h=(lo+hi)*.5;vv=tsin(h)+signB*2*np.sin(h*.5)**2
  go=vv<x if increasing else vv>x
  lo=np.where(go,h,lo);hi=np.where(go,hi,h)
 h=(lo+hi)*.5;residual(tsin(h)+signB*2*np.sin(h*.5)**2,x);der=np.abs(2*np.sin(h*.5)**2+signB*np.sin(h))
 assert np.min(der)>0 and np.all(np.isfinite(der)),('singular_sample',L)
 return np.bincount(ri,weights=1/der,minlength=len(anchors))
def eval_density(L,e,anchors,offsets):
 ans=[]
 for i in range(0,len(anchors),32):
  A=np.asarray(anchors[i:i+32],dtype=np.float64);O=np.asarray(offsets[i:i+32],dtype=np.float64)
  if e<=1:ans.append(base_monotone(L,e,A,O));continue
  a,B,G,cc=geometry(L,e);s=max(PI,G)
  # Enumerate full support of lifted F, with one endpoint guard each side.
  j=np.arange(math.floor(L/2-s*L/(2*PI))-1,math.ceil(L/2+s*L/(2*PI))+2,dtype=np.float64)
  z=branch_density(L,j,A,O,cc[0],-PI+a,0,-B,-PI-G,0,True)
  z+=branch_density(L,j,A,O,cc[0],0,a,-B,-G,0,False)
  z+=branch_density(L,j,A,O,cc[1],-a,0,B,0,G,False)
  z+=branch_density(L,j,A,O,cc[1],0,PI-a,B,0,PI+G,True)
  ans.append(z/L)
 return np.concatenate(ans)
def nodes(L,e,order):
 cuts=[0.,1.]
 if e>1:cuts.extend(c[1] for c in geometry(L,e)[3])
 cuts=sorted(set(cuts));g,w=leggauss(order);an=[];off=[];ww=[];p=3 if e==1 else 2
 # Each half anchored separately and offset represented independently, protecting tiny singular distances.
 for a,b in zip(cuts[:-1],cuts[1:]):
  if b<=a:continue
  width=(b-a)/2
  for anchor,sign in ((a,1),(b,-1)):
   for s0,s1 in zip((0,1/16,1/4),(1/16,1/4,1)):
    t=s0+(s1-s0)*(g+1)/2;dt=w*(s1-s0)/2
    an.extend(np.full_like(t,anchor));off.extend(sign*width*t**p);ww.extend(dt*p*width*t**(p-1))
 return np.array(an),np.array(off),np.array(ww),cuts
def root_check(L,e,retain=False):
 rows=[];last=None
 for order in ORD:
  ROOT_RESID[:]=[0.,0.];a,o,w,c=nodes(L,e,order);q=eval_density(L,e,a,o);u=a+o
  out=moments(q,w,u,L,e);out.update(order=order,quadrature_points=len(q),quadrature_weight_sum=float(w.sum()),max_inverse_residual_radians=ROOT_RESID[0],max_relative_inverse_residual=ROOT_RESID[1],ratios=ratios(out,e,L))
  rows.append(out);last=(q,w)
 r=rows[-1];co=rows[0];rel={k:abs(co[k]-r[k])/max(abs(r[k]),1e-300) for k in ('D','D_rev','H2','V')}
 discrep=max(abs(r['mass']-1),*(max(abs(v['numerical_real']-v['Bessel']),abs(v['numerical_imag'])) for v in r['harmonics']))
 row={'eps':e,'L':L,'cuts':c,'orders':rows,'relative_order_error':rel,'max_mass_or_harmonic_error':discrep,
      'numerically_resolved':discrep<=2e-6 and rel['D']<=2e-3 and rel['V']<=2e-3,
      'fold_residue_cyclic_gap':None if e<=1 else abs(((geometry(L,e)[3][0][1]-geometry(L,e)[3][1][1]+.5)%1)-.5)}
 return (row,last) if retain else row
def convdist(logq,w,n,h):
 a=np.rint(logq/h).astype(np.int64);amin=int(a.min());amax=int(a.max());k=a-amin
 p=np.bincount(k,weights=w,minlength=amax-amin+1);p=p/p.sum();size=n*(len(p)-1)+1;N=fft.next_fast_len(size,real=True)
 if N>2**20:return None
 res=fft.irfft(fft.rfft(p,n=N)**n,n=N)[:size];neg=float(-res[res<0].sum());mass=float(res.sum());res=np.maximum(res,0);res/=res.sum()
 return res,n*amin,{'FFT_len':int(N),'negative_mass':neg,'unclipped_mass':mass}
def finite(q,w,D,V,M,t):
 n=max(1,int(round(((t*np.sqrt(V)+np.sqrt(t*t*V+4*D*np.log(M)))/(2*D))**2)))
 actual=(n*D-np.log(M))/np.sqrt(n*V)
 if n>256:return {'M':M,'target_t':t,'n':n,'actual_t':actual,'status':'n_cap'}
 logq=np.log(q);rows=[]
 for h in (.02,.01):
  z0=convdist(logq,w,n,h);z1=convdist(logq,w*q,n,h)
  if z0 is None or z1 is None:rows.append({'h':h,'status':'FFT_cap'});continue
  p0,k0,err0=z0;p1,k1,err1=z1;assert k0==k1 and len(p0)==len(p1)
  if max(err0['negative_mass'],err1['negative_mass'])>1e-8:rows.append({'h':h,'status':'roundoff','null':err0,'alt':err1});continue
  idx=np.arange(len(p0));cp=np.cumsum(p0);cp[-1]=1.;cdf=lambda i:np.where(i<0,0.,cp[np.clip(i,0,len(cp)-1)])
  mp_low=float(np.dot(p1,cdf(idx-1)**(M-1)));mp_high=float(np.dot(p1,cdf(idx)**(M-1)))
  br_low=float(np.dot(p1,cdf(idx-n-1)**(M-1)));br_hi=float(np.dot(p1,cdf(idx+n)**(M-1)))
  s=h*(idx+k1);a=2.;tail=lambda x:float(p1[s>x].sum())
  tv_low=max(0.,tail(np.log(M)+a)-np.exp(-a));tv_high=min(1.,tail(np.log(M)-a)+np.exp(-a/2))
  rows.append({'h':h,'status':'ok','null':err0,'alt':err1,'MAP_discrete_tie_low':mp_low,'MAP_discrete_tie_high':mp_high,
    'MAP_grid_rounding_bracket':[br_low,br_hi],'TV_truncation_approximate_bracket':[tv_low,tv_high]})
 return {'M':M,'target_t':t,'n':n,'actual_t':actual,'normal_target':float(special.ndtr(actual)),'status':'approximate','grids':rows}
def main():
 assert not OUT.exists();start=timer();record={'versions':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'mpmath':mp.__version__},'cap':CAP,'subcritical':[],'small_epsilon':[],'root_checks':[],'root_subcritical':[],'near_collisions':[],'symbolic_alias':[],'finite_size':[],'complete':False,'CU':0}
 def check(name):
  if timer()-start>=CAP:record.update(resource_cap=True,elapsed_seconds=timer()-start,next_row=name);save(record);raise SystemExit(0)
 def add(key,row):
  record[key].append(row);record['elapsed_seconds']=timer()-start;save(record);print(key,{k:row[k] for k in ('eps','L','status','numerically_resolved','M','target_t') if k in row},flush=True)
 for e in EPS_SUB:
  for L in LS_SUB:check(('subcritical',e,L));add('subcritical',bessel_check(L,e))
 for e in (.05,.1,.2,.4):
  check(('small_epsilon',e));r=bessel_check(4,e)
  if r['status']=='ok':
   z=r['orders'][-1];r.update(D_over_eps8=z['D']/e**8,V_over_eps8=z['D']*z['V_over_D']/e**8)
  add('small_epsilon',r)
 for e in (.9,.99):
  for L in (16,64):
   check(('root_subcritical',e,L));r=root_check(L,e);b=bessel_check(L,e)['orders'][-1];r.update(D_root_over_Bessel=r['orders'][-1]['D']/b['D'],V_root_over_Bessel=r['orders'][-1]['V']/(b['D']*b['V_over_D']));add('root_subcritical',r)
 caches={}
 for e in (1.,)+EPS_FOLD:
  for L in LS:
   check(('root_checks',e,L));r,cache=root_check(L,e,True);add('root_checks',r)
   if L==16 and e in (1.,2.5):caches[e]=(r,cache)
 G=lambda x:np.sqrt(x*x-1)-np.arccos(1/x)
 with mp.workdps(80):
  alias=mp.findroot(lambda x:mp.sqrt(x*x-1)-mp.acos(1/x)-mp.pi/4,(mp.mpf('1.8'),mp.mpf('2.5')));alias_text=mp.nstr(alias,75)
 for L in (64,256,1024):
  check(('symbolic_alias',L));r=root_check(L,float(alias));r.update(symbolic_condition='sqrt(eps^2-1)-acos(1/eps)=pi/4',eps_mp=alias_text,computed_float_not_exact_alias=True);add('symbolic_alias',r)
 for L in (256,1024):
  near=round(L*G(2.5)/PI)
  for d in (.01,1e-5,1e-8):
   for sign in (-1,1):
    check(('near_collision',L,d,sign));e=optimize.brentq(lambda x:G(x)-PI*(near+sign*d)/L,1.5,3.5,xtol=1e-14);r=root_check(L,e);r.update(target_distance=d,target_sign=sign,target_integer=near);add('near_collisions',r)
 for e in (1.,2.5):
  r,(q,w)=caches[e];D=r['orders'][-1]['D'];V=r['orders'][-1]['V']
  for M in (64,512,4096):
   for t in (-1.,0.,1.):
    check(('finite_size',e,M,t));v=finite(q,w,D,V,M,t) if r['numerically_resolved'] else {'M':M,'target_t':t,'status':'base_quadrature_unresolved'};v.update(eps=e,L=16,base_mass=float(w.sum()),alternative_mass=float(np.dot(w,q)));add('finite_size',v)
 record.update(complete=True,resource_cap=False,elapsed_seconds=timer()-start);save(record)
if __name__=='__main__':main()
