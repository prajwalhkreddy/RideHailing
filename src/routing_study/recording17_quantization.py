"""E4: ten training-fitted midpoint bins on normalized public features only."""
import numpy as np

CONTRACT = 'RECORDING17_E4_18D_QUANTIZED_10BIN_V1'


class NormalizedMidpoints:
    def __init__(self, low, high):
        self.low=np.asarray(low,np.float64);self.high=np.asarray(high,np.float64)
        if (self.low.shape!=(18,) or self.high.shape!=(18,) or
                not np.isfinite(self.low).all() or not np.isfinite(self.high).all() or
                (self.high<self.low).any()):
            raise ValueError('Invalid frozen feature ranges')
        self.delta=(self.high-self.low)/10
        self.edges=np.stack([np.linspace(a,b,11,dtype=np.float64) for a,b in zip(self.low,self.high)])

    @classmethod
    def fit(cls,x,present):
        x=np.asarray(x);present=np.asarray(present)
        if x.shape!=present.shape or x.shape[-1]!=18 or present.dtype!=np.bool_ or not np.isfinite(x).all():
            raise ValueError('Invalid normalized training features')
        x=x.reshape(-1,18);present=present.reshape(-1,18)
        if not present.any(0).all():raise ValueError('Feature without training support')
        return cls([x[present[:,j],j].min() for j in range(18)],
                   [x[present[:,j],j].max() for j in range(18)])

    def apply(self,x,present):
        x=np.asarray(x);present=np.asarray(present)
        if x.shape!=present.shape or x.shape[-1]!=18 or present.dtype!=np.bool_ or not np.isfinite(x).all():
            raise ValueError('Invalid normalized model state')
        shape=x.shape;a=x.reshape(-1,18).astype(np.float64);m=present.reshape(-1,18)
        q=np.zeros_like(a);bins=np.full(a.shape,-1,np.int16);rows=[]
        for j in range(18):
            valid=m[:,j];values=a[valid,j]
            # Stored float64 edges define exact boundary membership, avoiding epsilon heuristics.
            k=np.clip(np.searchsorted(self.edges[j],values,side='right')-1,0,9)
            result=self.low[j]+(k+.5)*self.delta[j]
            if self.delta[j]==0:result=np.full(len(values),self.low[j]);k=np.zeros(len(values),int)
            q[valid,j]=result;bins[valid,j]=k
            error=result.astype(np.float32).astype(float)-values
            rows.append(dict(feature=j,present=int(valid.sum()),missing=int((~valid).sum()),
                below_range=int((values<self.low[j]).sum()),above_range=int((values>self.high[j]).sum()),
                saturation_count=int(((values<self.low[j])|(values>self.high[j])).sum()),
                normalization_above_one=int((values>1).sum()),normalization_below_zero=int((values<0).sum()),
                zero_range=bool(self.delta[j]==0),mean_absolute_error=float(np.mean(abs(error))) if len(error) else 0.,
                maximum_absolute_error=float(np.max(abs(error))) if len(error) else 0.))
        return q.reshape(shape).astype(np.float32),bins.reshape(shape),rows

    def state(self):
        return dict(low=self.low.tolist(),high=self.high.tolist(),delta=self.delta.tolist(),edges=self.edges.tolist(),
            bins=10,fit='Supported E1 training float32 normalized public features only; no development fitting',
            arithmetic='float64 bin edges/midpoints, float32 model input',
            boundary='Left closed/right open; exact maximum belongs to bin9; below/above saturate to edge midpoint',
            constant='Retain training constant; bin0; count values outside constant as saturation',
            missing='Retain original missing mask; zero public encoding; never fit absent entries')
