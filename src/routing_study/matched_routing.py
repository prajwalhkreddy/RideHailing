"""Matched nine-action estimands from saved logits and independent responses."""
import numpy as np
from .distribution_validation import masked_log_softmax,summarize

VERSION='RECORDING18_MATCHED_TEACHER_AND_IMMEDIATE_UTILITY_V1'


def matched_metrics(logits,q,mask,immediate_u1):
    """Equal weight per context; fractional q preserves preference mixtures."""
    z=np.asarray(logits,float);q=np.asarray(q,float);m=np.asarray(mask)
    u=np.asarray(immediate_u1,float)
    if not np.isfinite(z).all() or u.shape!=z.shape or not np.isfinite(u[m]).all():
        raise ValueError('Nonfinite logits or supported raw utility')
    lp=masked_log_softmax(z,m);metrics=summarize(q,lp,m)
    p=np.exp(lp);greedy=p.argmax(1);cm=np.zeros((9,9))
    for a in range(9):np.add.at(cm[a],greedy,q[:,a])
    actual=cm.sum(1);pred=cm.sum(0)
    precision=np.divide(cm.diagonal(),pred,out=np.zeros(9),where=pred>0)
    recall=np.divide(cm.diagonal(),actual,out=np.zeros(9),where=actual>0)
    metrics.update(accuracy=float(np.trace(cm)/len(q)),balanced_accuracy=float(recall[actual>0].mean()),
        nonstay_recall=float(cm.diagonal()[1:].sum()/actual[1:].sum()) if actual[1:].sum() else 0.,
        greedy_stay_fraction=float((greedy==0).mean()),
        expected_immediate_u1=float(np.sum(p*np.where(m,u,0.),axis=1).mean()),
        greedy_immediate_u1=float(u[np.arange(len(u)),greedy].mean()),
        invalid_greedy_actions=int((~m[np.arange(len(m)),greedy]).sum()))
    return metrics,cm,precision,recall


def selected_teacher_utility(labels,private_utilities,weights,*,support=None):
    """Keep private-preference/action coupling before taking population means."""
    y=np.asarray(labels);u=np.asarray(private_utilities,float);w=np.asarray(weights,float)
    if (u.ndim!=3 or u.shape[-1]!=9 or y.shape!=u.shape[:2] or w.shape!=(u.shape[1],)
        or not np.issubdtype(y.dtype,np.integer) or (y<0).any() or (y>8).any()
        or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1,atol=1e-12,rtol=0)):
        raise ValueError('Invalid coupled teacher utility population')
    selected=np.take_along_axis(u,y[...,None],axis=2)[...,0]
    if not np.isfinite(selected).all():raise ValueError('Nonfinite selected teacher utility')
    if support is None:return selected@w
    support=np.asarray(support)
    if support.shape!=(len(y),9) or support.dtype!=np.bool_:raise ValueError('Conditional teacher support shape')
    eligible=np.take_along_axis(support,y,axis=1);mass=eligible@w
    if (mass<=0).any():raise ValueError('No retained private teacher mass')
    return (np.where(eligible,selected,0.)@w)/mass


def common_support(logits,teachers,masks):
    """Explicit secondary conditioning only; never silently change primary q."""
    names=list(logits);common=np.logical_and.reduce([masks[k] for k in names])
    mass={k:np.sum(np.where(common,q,0.),axis=1) for k,q in teachers.items()}
    keep=common.any(1)
    for v in mass.values():keep &= v>0
    if not keep.any():raise ValueError('No shared evaluable teacher support')
    conditional={k:np.where(common[keep],q[keep],0.)/mass[k][keep,None] for k,q in teachers.items()}
    return dict(label='SECONDARY_COMMON_SUPPORT_CONDITIONAL_Q_AND_P',kept=keep,mask=common[keep],
        logits={k:v[keep] for k,v in logits.items()},teachers=conditional,
        retained_teacher_mass={k:v[keep] for k,v in mass.items()},
        omitted_contexts=int((~keep).sum()))
