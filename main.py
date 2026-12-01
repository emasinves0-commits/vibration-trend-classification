import json,os
M=lambda x:sorted(x)[len(x)//2]
T=lambda x:sum(sorted(x)[len(x)//5:len(x)-len(x)//5])/(len(x)-2*(len(x)//5))
R,S,P,N,E="sustained_rise","step_stable","spike_recovery","no_change","insufficient_data"
def C(t,v):
 p=[x for x in zip(t,v) if abs(x[1])<1e308];t=[a for a,b in p];v=[b for a,b in p]
 n=len(t);s=sorted(v);th=0
 bg,bi=max(((s[i]/s[i-1],i) for i in range(3,n-2) if s[i-1]>0),default=(0,-1))
 if bg>=3:
  g=(s[bi-1]*s[bi])**.5;ht=[t[j] for j in range(n) if v[j]>=s[bi]];lo=[t[j] for j in range(n) if v[j]<g]
  if not(lo and lo[-1]>ht[-1]+7) and (sum(1 for x in lo if ht[0]<x<ht[-1])>=2 or bg>=6):th=g
 a=[(t[i],v[i]) for i in range(n) if v[i]>=th];at=[x[0] for x in a];av=[x[1] for x in a];m=len(av)
 if m<15 or at[-1]-at[0]<14:return E,None
 rm=[M(av[max(0,i-2):i+3]) for i in range(m)]
 nz=M([abs(av[i+1]-av[i]) for i in range(m-1)])/.6745 or .05*M(av) or 1
 Q=[0]*(m+1);W=[0]*(m+1)
 for i in range(m):Q[i+1]=Q[i]+rm[i];W[i+1]=W[i]+rm[i]*rm[i]
 def CS(a,b):
  y=Q[b]-Q[a];return max(W[b]-W[a]-y*y/(b-a),0)
 ks=min(range(6,m-6),key=lambda k:CS(0,k)+CS(k,m));pm=M(rm[:ks]);qm=M(rm[ks:]);b=M(rm[:max(8,m//2)])
 def ON(j):return (at[j-1]+at[j])/2 if j>0 and at[j]-at[j-1]<=7 else at[j]
 band=max(.22*b,1.2*nz);th2=b+band
 st=None;runs=[]
 for i in range(m+1):
  if i<m and rm[i]>th2:
   if st is None:st=i
  elif st is not None:runs.append((st,i-1,max(rm[st:i])));st=None
 lab=None;on=None
 for a2,b2,pk in sorted(runs,key=lambda r:-r[2]):
  if b2-a2>=2 and at[b2]-at[a2]>=1.8 and m-b2>=6 and at[-1]-at[b2]>=7 and T(av[b2+1:b2+31])<b+.45*(pk-b) and pk>=1.25*b and (a2<2 or pk>1.12*max(rm[:a2])):
   up=a2+2;c=0;j=up;h=b+.5*band
   for q in range(up,-1,-1):
    c+=av[q]>=h
    if av[q]>=h and c>=.8*(up-q+1):j=q
   lab,on=P,(at[j-1]+(.35 if av[j]>=.8*pk else .7)*(at[j]-at[j-1]) if j>0 and at[j]-at[j-1]>7 else ON(j));break
 if lab is None:
  A=T(av[:m//5]);Cc=T(av[-max(10,m//4):-5])
  se=(M([abs(x-pm) for x in rm[:ks]])**2/ks+M([abs(x-qm) for x in rm[ks:]])**2/(m-ks))**.5
  if Cc-A>max(.09*b,5*se) and qm-pm>max(.05*b,2.5*se):
   L=m-ks
   sm=(T(rm[ks+L//2:])-T(rm[ks:ks+L//2])) if L>=4 else 0
   if Cc-A>.28*b and sm>.25*(Cc-A):lab=R
   else:
    j=ks;md=pm+.45*(qm-pm)
    while j>0 and rm[j-1]>=md and at[j]-at[j-1]<=7:j-=1
    if T(rm[max(0,j-16):max(1,j-6)])-A<=.3*(Cc-A):lab,on=S,ON(j)
 if lab==R:
  ini=sorted(av[:max(6,m//6)])[max(6,m//6)//4];thr=ini+.7*nz;j=ks
  while j>0 and av[j-1]>=thr:j-=1
  if j>0 and at[j]-at[j-1]>7 and av[j-1]<thr:on=at[j]
  else:
   e=j;l=j
   while e+1<m and rm[e+1]<=rm[j]+nz:
    e+=1
    if rm[e]<=rm[j]+.5*nz:l=e
   if at[l]-at[j]>=10 and rm[l]-rm[j]<=.5*nz and rm[-1]-rm[l]>=16*(rm[l]-rm[j]+.1*nz):j=l+1
   on=ON(j)
 if lab is not None:
  k=sum(x<on for x in at)
  if k>=6 and at[k-1]-at[0]>=10 and m-k>=7 and at[-1]-at[k]>=14:return lab,on
  if k<6 or at[k-1]-at[0]<10:return N,None
 d=None
 for ec in range(2,6):
  dd=m-ec
  if dd<6:continue
  pl=T(av[max(0,dd-15):dd]);bd=max(.25*pl,2*nz)
  if all(x>pl+bd for x in av[dd:]) and av[dd-1]<=pl+bd:d=dd;break
 if d is not None and at[-1]-(at[d-1]+at[d])/2<7:return E,None
 return N,None
I=os.getenv("MAKEFUN_INPUT_DIR","/input");O=os.getenv("MAKEFUN_OUTPUT_DIR","/output")
os.makedirs(O,exist_ok=True)
for fn in os.listdir(I):
 if fn[-3:]==".in":
  try:d=json.load(open(I+"/"+fn));lab,on=C(d["timestamps"],d["values"])
  except Exception:lab,on=E,None
  json.dump({"label":lab,"onset_time":on if lab in (R,S,P) else None},open(O+"/"+fn[:-3]+".out","w"))
