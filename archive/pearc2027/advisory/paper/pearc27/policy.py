"""Predictor fit, multiplier calibration, escalation, burst condition and the paper's reliability metrics.

Copied unchanged from (sha256 prefixes):
  analysis/100_gate_drift/run.py                          f1bd7284a97cd52d  KS, minute, fit
  analysis/74_operational_policy_comparison/run.py        7871cea95a056ac2  breaker
  analysis/maintenance_replay_2026-10-01/run.py           8eb4422d0a0eaac8  k_alarm, allowance
  analysis/maintenance_2026_holdout/burst.py              f2bc2e20bd9eaae1  burst_flags (+ its tests)
  analysis/f2_reread_amendment5_2026-10-02/run.py         e72526608c4d1b23  waste, per-day sums, measures
  analysis/80_resource_weighted_rescoring/run.py          595f360a3a6a7934  tare_metrics (its `metrics`)
Changes, and only these:
  * `fit` calls paper's `features` module in place of experiment 32's module object `b`;
  * `per_day` takes the arm list as an argument (the source used a module constant);
  * added `clopper_pearson_upper` and `verdict_a9`: the paper criteria with U per Amendment 9
    (method/PAPER_SUCCESS_CRITERIA_2026-10-02.md), which the F2 reread predates.
"""
import heapq
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import features as b

KS = [1, 2, 5, 8, 12, 20, 35, 60]
DAY = 86400


def minute(x): return np.maximum(60., np.ceil(np.asarray(x)/60)*60)


# --- experiment 100 ------------------------------------------------------------------------------

def fit(d,origin,gate,names,cats):
 cal_start=(pd.Timestamp(origin,unit='s',tz='UTC')-pd.DateOffset(months=6)).timestamp()
 st=d.submit_time.to_numpy();en=d.endTime.to_numpy();tr=(st<cal_start)&(en<cal_start)
 ca=(st>=cal_start)&(st<origin)&(en<origin)&d.formula_seconds.gt(0).to_numpy()
 if tr.sum()<200 or ca.sum()<50:return None
 x=b.encode(d,tr,names,cats);imp=SimpleImputer(keep_empty_features=True);sc=StandardScaler();xt=sc.fit_transform(imp.fit_transform(x[tr]));xx=sc.transform(imp.transform(x))
 with threadpool_limits(limits=2):m=Ridge(alpha=1.).fit(xt,np.log10(d.cpu_time.to_numpy()[tr]));pred=10**np.clip(m.predict(xx),-6,12)
 lc=ca&gate;y=d.cpu_time.to_numpy();mw=d.formula_seconds.to_numpy();feasible=[]
 for k in KS:
  if lc.sum()>=50:
   a=minute(np.minimum(k*pred[lc],mw[lc]))
   if np.mean(y[lc]>a)<=.01:feasible.append((float(a.sum()),k))
 k=min(feasible)[1] if feasible else None
 meta=dict(origin=float(origin),cal_start=float(cal_start),train=int(tr.sum()),cal=int(ca.sum()),accepted_cal=int(lc.sum()),train_max_end=float(en[tr].max()),cal_max_end=float(en[ca].max()),k=k)
 assert meta['train_max_end']<cal_start and meta['cal_max_end']<origin
 return pred,k,meta


# --- experiment 74 ------------------------------------------------------------------------------

def breaker(d,pred,strict=True):
    """Submission sorts before equal-time completions in primary replay."""
    sub=d.submit_time.to_numpy(); end=d.endTime.to_numpy()
    accepted=d.accepted.to_numpy(bool); cl=d.cluster.fillna(-999).astype(str).to_numpy()
    over=d.cpu_time.to_numpy()>8*pred
    events=[]
    for i in range(len(d)):
        events.append((sub[i],0 if strict else 1,i,False))
        if accepted[i]: events.append((end[i],1 if strict else 0,i,True))
    events.sort(); hist={}; state={}; flag=np.zeros(len(d),bool)
    for _,_,i,complete in events:
        c=cl[i]
        if complete:
            h=hist.setdefault(c,deque(maxlen=10)); h.append(bool(over[i]))
            if len(h)==10:
                if sum(h)/10>=.1: state[c]=True
                elif sum(h)/10<=.05: state[c]=False
        else: flag[i]=state.get(c,False)
    return flag


# --- maintenance replay ------------------------------------------------------------------------

def k_alarm(k):
 if k is None:return None
 up=[v for v in KS if v>=3*k];return min(up) if up else None


def allowance(pred,k,accepted,flag,mw):
 """Per-row multiplier at submission; formula on rejection, no k, or alarm without a k_alarm."""
 kk=np.array([(k_alarm(ki) if f else ki) if ki is not None else None for ki,f in zip(k,flag)],dtype=object)
 fb=(~accepted)|np.array([v is None for v in kk])
 mult=np.array([v if v is not None else 0 for v in kk],float)
 return minute(np.where(fb,mw,np.minimum(mult*pred,mw))),fb


# --- burst condition (maintenance_2026_holdout/burst.py) ---------------------------------------

BATCH=100;RATIO=1.5;WINDOW=86400;HISTORY=10

def burst_flags(st,en,user,cluster,y,pred,rows,flag_mask):
 """rows: indices to process, already in processing order. flag_mask: which rows may be flagged."""
 subs=defaultdict(deque);hist=defaultdict(lambda:deque(maxlen=HISTORY));done=[];flags=np.zeros(len(st),bool)
 for i in rows:
  t=st[i]
  while done and done[0][0]<t:
   _,j=heapq.heappop(done)
   if user[j] is not None:hist[user[j]].append(float(y[j]/pred[j]))
  u=user[i]
  if u is not None:
   q=subs[(u,cluster[i])]
   while q and q[0]<=t-WINDOW:q.popleft()
   q.append(t)
   if flag_mask[i] and len(q)>=BATCH:
    h=hist[u];flags[i]=len(h)<HISTORY or float(np.median(h))>RATIO
  heapq.heappush(done,(float(en[i]),int(i)))
 return flags


# --- paper criteria (F2 reread, with Amendment 9's U) ------------------------------------------

def waste(y, a, c):
    """HARP double-and-rerun: core-seconds burned by killed attempts (Amendment 5 §A5.2)."""
    y, a, c = (np.asarray(v, float) for v in (y, a, c))
    over = y > a
    m = np.zeros_like(y)
    m[over] = np.ceil(np.log2(y[over] / a[over]) - 1e-12)
    return np.where(over, c * a * (2 ** m - 1), 0.), m.astype(int)


def per_day(d, arms):
    """Per-day sums so the day-block bootstrap is a resample of rows of this frame."""
    y, f = d.cpu_time.to_numpy(float), d.formula_reference.to_numpy(float)
    c = np.where(d.cok, d.CPUCount.fillna(0).to_numpy(float), 0.)
    wf, _ = waste(y, f, c)
    cols = dict(n=np.ones(len(d)), f=f, cf=c * f, cy=c * y, wf=wf)
    for a in arms:
        al = d['a_' + a].to_numpy(float); wa, _ = waste(y, al, c)
        cols.update({f'a_{a}': al, f'ca_{a}': c * al, f's_{a}': (y > al).astype(float), f'w_{a}': wa})
    return pd.DataFrame(cols).groupby(d.day.values).sum()


def measures(t, a):
    return dict(A=t[f'a_{a}'] / t.f, A_cpu=t[f'ca_{a}'] / t.cf, U=t[f's_{a}'] / t.n,
                W=(t[f'w_{a}'] - t.wf) / t.cy)


def clopper_pearson_upper(k, n, level=.95):
    """Exact one-sided upper confidence bound on a binomial rate."""
    if n == 0:
        return float('nan')
    return 1.0 if k >= n else float(beta.ppf(level, k + 1, n - k))


def verdict_a9(A, Ac, U, WU):
    """Paper criteria (Amendment 5, U per Amendment 9). U and WU are one-sided 95% upper bounds."""
    if A > .5 or Ac > .5: return 'FAIL'
    return 'PASS' if (U <= .02 and WU <= .02) else 'INCONCLUSIVE'


# --- experiment 80 ------------------------------------------------------------------------------

def tare_metrics(y, p, c):
    """TARE eq. 1-6. a_i = min(p/y, y/p); A_geo weights the log error by c_i."""
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(c) & (y > 0) & (p > 0) & (c > 0)
    y, p, c = y[ok], p[ok], c[ok]
    if len(y) == 0:
        return None
    e = np.abs(np.log(p / y))          # absolute log ratio
    a = np.exp(-e)                     # = min(p/y, y/p)
    return dict(n=int(len(y)),
                A_mean=float(a.mean()),
                A_geo=float(np.exp(-np.sum(c * e) / np.sum(c))),
                UnderRate=float(np.mean(p < y)),
                UnderRate_w=float(np.sum(c * (p < y)) / np.sum(c)))
