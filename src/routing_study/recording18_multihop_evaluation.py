"""Frozen 36D adapter: equal-context distribution metrics, independent raw U1.

No training API. Target opportunities and physically achieved first-hop U1 are
different estimands. Synthetic/technical probes are not final evaluations.
"""
import json
from pathlib import Path

import numpy as np

from .checkpoint import atomic
from .core import u1, fingerprint
from .distribution_validation import masked_log_softmax, distribution_metrics, summarize
from .optimizer_state_control import logit_metrics
from .recording17_recovery import utc_strings
from .recording18_multihop import decision, RULES

VERSION='RECORDING18_36D_FROZEN_EVALUATION_ADAPTER_V1'
GROUPS={'H05':(1.,0.,0.),'H10':(0.,1.,0.),'H15':(0.,0.,1.),'MIXED':(.5,.25,.25)}
PBASE=22.354198442390455


def utility_responses(context,*,rule):
    """No logits/policy input: three raw private preferences, never resampled."""
    if rule not in RULES:raise ValueError('Explicit teacher convention required')
    mask=context['utility_evaluable_action_mask']
    labels=[];immediate=[];target=[];teacher_target=[];teacher_immediate=[]
    for multiplier in (.5,1.,1.5):
        d=decision(context,multiplier*PBASE,rule=rule)
        immediate.append([u1(multiplier*PBASE,*context['physical_raw'][a],sigma_floor=1e-6)
                          if mask[a] else 0. for a in range(9)])
        # Best supported represented target conditional on a physical action;
        # this is an opportunity statistic, not a claim of executed arrival.
        target.append([max(r['target_u1'] for r in d['candidates']
                           if r['eligible'] and r['first_action']==a) if mask[a] else 0.
                       for a in range(9)])
        labels.append(d['action']);teacher_target.append(d['target_u1']);teacher_immediate.append(d['immediate_u1'])
    return dict(labels=np.asarray(labels),immediate=np.asarray(immediate),target=np.asarray(target),
        teacher_target=np.asarray(teacher_target),teacher_immediate=np.asarray(teacher_immediate))


def evaluate_logits(contexts,logits,*,rule,context_ids,times):
    """Pure numerical evaluator on supplied logits; no model construction."""
    n=len(contexts);z=np.asarray(logits,float)
    if not n or z.shape!=(n,9) or not np.isfinite(z).all() or len(context_ids)!=n or len(times)!=n:
        raise ValueError('Evaluation population/logits mismatch')
    if len(set(context_ids))!=n:raise ValueError('Duplicate evaluation context identities')
    stamps,_=utc_strings(times)
    if any(c['state'].shape!=(36,) for c in contexts):raise ValueError('36D evaluation required')
    masks=np.stack([c['utility_evaluable_action_mask'] for c in contexts])
    lp=masked_log_softmax(z,masks);p=np.exp(lp);greedy=p.argmax(1)
    raw=[utility_responses(c,rule=rule) for c in contexts]
    labels=np.stack([r['labels'] for r in raw]);rows=[];summaries=[];confusions=[]
    for group,weights in GROUPS.items():
        w=np.asarray(weights)
        q=np.zeros((n,9))
        for j in range(n):np.add.at(q[j],labels[j],w)
        counts=np.rint(q*1000).astype(int)
        if not np.array_equal(counts.sum(1),np.full(n,1000)) or (q[~masks]!=0).any():
            raise ValueError('Independent response accounting/support')
        metrics=distribution_metrics(q,lp,masks)
        summary=summarize(q,lp,masks)  # PRIMARY: one equal weight per public context.
        active=np.flatnonzero(w)
        classification,cm,precision,recall,_,_=logit_metrics(
            np.repeat(z,len(active),axis=0),labels[:,active].ravel(),
            np.repeat(masks,len(active),axis=0),np.tile(w[active],n))
        for a in range(9):
            for b in range(9):confusions.append(dict(group=group,teacher=a,predicted=b,equal_context_mass=float(cm[a,b])))
        util=[]
        for j,c in enumerate(contexts):
            immediate=w@raw[j]['immediate'];target=w@raw[j]['target']
            values=dict(teacher_target_u1=float(w@raw[j]['teacher_target']),
                teacher_firsthop_u1=float(w@raw[j]['teacher_immediate']),
                policy_expected_immediate_u1=float(immediate@p[j]),
                policy_greedy_immediate_u1=float(immediate[greedy[j]]),
                policy_expected_target_opportunity_u1=float(target@p[j]),
                policy_greedy_target_opportunity_u1=float(target[greedy[j]]))
            util.append(values)
            row=dict(context_id=context_ids[j],timestamp_utc=str(stamps[j]),origin=c['origin'],group=group,
                responses=1000,**{k:float(v[j]) for k,v in metrics.items()},**values)
            row.update({f'predicted_{a}':float(p[j,a]) for a in range(9)})
            row.update({f'empirical_{a}':float(q[j,a]) for a in range(9)})
            row.update({f'response_count_{a}':int(counts[j,a]) for a in range(9)})
            rows.append(row)
        summaries.append(dict(group=group,estimand='EQUAL_PUBLIC_CONTEXT_PRIMARY',**summary,
            **{k:classification[k] for k in ('accuracy','balanced_accuracy','nonstay_recall','stay_fraction','masked_ce')},
            **{k:float(np.mean([r[k] for r in util])) for k in util[0]},
            class_precision=precision.tolist(),class_recall=recall.tolist()))
    result=dict(version=VERSION,teacher_rule=rule,context_population_fingerprint=fingerprint(
        dict(ids=list(context_ids),times=stamps.tolist(),sources=[c['source_identity'] for c in contexts])),
        rows=rows,summaries=summaries,confusions=confusions)
    # All scientific values must be finite. Masked -inf log-p stays internal.
    json.dumps(result,allow_nan=False)
    return result


def evaluate_frozen(policy,contexts,*,rule,context_ids,times):
    if policy.binding['teacher_rule']!=rule:raise ValueError('Mixed checkpoint/evaluation teacher contracts')
    if any(c['membership_contract_fingerprint']!=policy.binding['membership'] for c in contexts):
        raise ValueError('Mixed checkpoint/evaluation geometry contracts')
    before=[a.copy() for a in policy.model.get_weights()]
    z=policy.logits(np.stack([c['state'] for c in contexts]))
    result=evaluate_logits(contexts,z,rule=rule,context_ids=context_ids,times=times)
    if any(not np.array_equal(a,b) for a,b in zip(before,policy.model.get_weights())):
        raise ValueError('Frozen evaluation changed weights')
    return result


def recover_evaluation(directory,binding,root,contexts,*,context_ids,times,output):
    """Finish interrupted technical export from committed weights, no updates."""
    from .recording18_multihop import recovery_mode, FrozenTwoHopPolicy
    mode,payload=recovery_mode(directory,binding,root)
    if mode!='EVALUATION_ONLY':raise ValueError('Training boundary not committed')
    result=evaluate_frozen(FrozenTwoHopPolicy(payload['state'],binding),contexts,
        rule=binding['teacher_rule'],context_ids=context_ids,times=times)
    blob=json.dumps(result,indent=2,allow_nan=False).encode()
    output=Path(output)
    if output.exists() and output.read_bytes()!=blob:raise ValueError('Conflicting immutable evaluation')
    atomic(output,blob)
    return result
