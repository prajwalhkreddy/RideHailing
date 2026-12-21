"""Isolated Recording 18 schedule; historical learners and experiments unchanged."""
import copy
import numpy as np
from .recording17 import FixedMemoryLearner

CONTRACT = 'RECORDING18_E7_ADAM_INVERSE_ROUND_V1'
SCHEDULE = {'formula': '0.1 / actual_fedavg_round', 'numerator': .1, 'first_round': 1, 'last_round': 500}
# Catastrophic numerical-stop thresholds, frozen before the pilot; never clipping.
DIVERGENCE_GUARDS = {'maximum_local_ce': 1e6, 'maximum_gradient_l2': 1e6,
                     'maximum_absolute_parameter': 1e4, 'maximum_global_change_l2': 1e4}


def round_rate(round_number):
    if not isinstance(round_number, (int, np.integer)) or not 1 <= round_number <= 500:
        raise ValueError('Schedule requires actual round 1..500')
    return .1 / int(round_number)


class ScheduledLearner(FixedMemoryLearner):
    def __init__(self, identity, seed=42):
        super().__init__(identity, seed=seed, hidden=(128,64))
        self.current_rate = None
        original_step = self.step
        def scheduled_step(x, y, masks):
            if self.current_rate is None:
                raise ValueError('Local step outside scheduled communication round')
            # FixedMemoryLearner restores each client's Adam variables immediately
            # before calling step. Override only its LR AFTER this restoration.
            self.optimizer.learning_rate.assign(self.current_rate)
            actual = float(self.optimizer.learning_rate.numpy())
            if actual != float(np.float32(self.current_rate)):
                raise ValueError('Effective Adam learning rate mismatch')
            values = original_step(x,y,masks)
            loss,norm,_ = values
            if not np.isfinite([float(loss),float(norm)]).all():
                raise FloatingPointError('Nonfinite local loss/gradient norm')
            if float(loss)>DIVERGENCE_GUARDS['maximum_local_ce']:
                raise FloatingPointError('LOCAL_CE_DIVERGENCE_GUARD')
            if float(norm)>DIVERGENCE_GUARDS['maximum_gradient_l2']:
                raise FloatingPointError('GRADIENT_DIVERGENCE_GUARD')
            for w in self.model.get_weights():
                if not np.isfinite(w).all() or np.max(np.abs(w))>DIVERGENCE_GUARDS['maximum_absolute_parameter']:
                    raise FloatingPointError('PARAMETER_DIVERGENCE_GUARD')
            return values
        self.step = scheduled_step

    def train_round(self,x,y,masks):
        self.current_rate = round_rate(self.federation_rounds+1)
        try:
            record,clients,indices = super().train_round(x,y,masks)
            effective = float(np.float32(self.current_rate))
            # Adam iterations and moments persist; every stored LR belongs to this round.
            lr_index = next(i for i,v in enumerate(self.optimizer.variables) if 'learning_rate' in v.name)
            for values in self.optimizers.values():
                if float(values[lr_index]) != effective:
                    raise ValueError('Client stored stale learning rate')
            if not np.isfinite(record['global_change_l2']) or record['global_change_l2']>DIVERGENCE_GUARDS['maximum_global_change_l2']:
                raise FloatingPointError('GLOBAL_UPDATE_DIVERGENCE_GUARD')
            record.update(learning_rate=self.current_rate,effective_learning_rate=effective,
                          max_client_ce=max(c['local_ce'] for c in clients),
                          max_gradient_l2=max(c['gradient_l2'] for c in clients),
                          max_absolute_parameter=max(float(np.abs(w).max()) for w in self.global_weights))
            for row in clients: row['effective_learning_rate']=effective
            return record,clients,indices
        finally:
            self.current_rate = None

    def state(self):
        state=super().state()
        state['learning_rate_contract']=CONTRACT
        state['learning_rate_schedule']=copy.deepcopy(SCHEDULE)
        state['divergence_guards']=copy.deepcopy(DIVERGENCE_GUARDS)
        return state

    def restore(self,state):
        if (state.get('learning_rate_contract')!=CONTRACT or state.get('learning_rate_schedule')!=SCHEDULE
                or state.get('divergence_guards')!=DIVERGENCE_GUARDS or not 0<=state['federation_rounds']<=500):
            raise ValueError('Incompatible learning-rate checkpoint contract')
        super().restore(state)
        self.current_rate=None
