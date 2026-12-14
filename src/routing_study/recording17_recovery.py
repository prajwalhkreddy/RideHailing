"""Evaluation-only timestamp migration; no training or policy changes."""
import contextlib
import copy
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL = 'RECORDING17_UTC_ISO_TIMESTAMP_SERIALIZATION_V1'
LEGACY_SHA256 = 'f65b0ef5c4e5edd8a3e75494c90a0adbeb5be81cb791ffcfe6113978812e0d3e'


def utc_strings(values):
    """Explicit Unicode ndarray, never a pandas extension/object array."""
    stamps = []
    for value in values:
        if type(value) not in (str, np.str_):
            raise ValueError('Timestamp must be an explicit string')
        t = pd.Timestamp(str(value))
        if pd.isna(t) or t.tzinfo is None:
            raise ValueError('Missing/naive timestamp')
        stamps.append(t.tz_convert('UTC'))
    if not stamps:
        raise ValueError('Empty timestamp population')
    return np.asarray([t.isoformat() for t in stamps], dtype=np.str_), np.asarray(
        [t.value for t in stamps], dtype=np.int64)


class _TimestampUnpickler(pickle.Unpickler):
    """Only the three constructors in this verified historical NumPy array."""
    def find_class(self, module, name):
        if (module, name) == ('numpy.core.multiarray', '_reconstruct'):
            return np.core.multiarray._reconstruct
        if (module, name) == ('numpy', 'ndarray'):
            return np.ndarray
        if (module, name) == ('numpy', 'dtype'):
            return np.dtype
        raise pickle.UnpicklingError('Unexpected timestamp pickle global')


def read_verified_legacy_times(study, sha):
    """One fixed local archive, pinned digest; not a general pickle loader."""
    path = Path(study) / 'inputs/development_contexts.npz'
    if sha(path) != LEGACY_SHA256:
        raise ValueError('Unrecognized legacy timestamp artifact')
    with zipfile.ZipFile(path) as z, z.open('times.npy') as f:
        version = np.lib.format.read_magic(f)
        if version != (1, 0):
            raise ValueError('Unexpected legacy NPY version')
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if shape != (7384,) or fortran or dtype != np.dtype(object):
            raise ValueError('Unexpected legacy timestamp schema')
        result = _TimestampUnpickler(f).load()
        if f.read(1):
            raise ValueError('Trailing timestamp pickle data')
    if type(result) is not np.ndarray or result.shape != (7384,) or result.dtype != object:
        raise ValueError('Unexpected timestamp container')
    if any(type(t) is not str for t in result):
        raise ValueError('Unexpected timestamp element type')
    utc_strings(result)  # Reject NaT/naive/malformed values.
    return result


def load_safe_archive(path):
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    if any(a.dtype.hasobject for a in arrays.values()):
        raise ValueError('Object array in evaluation archive')
    if str(arrays['timestamp_protocol']) != PROTOCOL or arrays['times'].dtype.kind != 'U':
        raise ValueError('Timestamp protocol mismatch')
    iso, ns = utc_strings(arrays['times'])
    if not np.array_equal(iso, arrays['times']) or not np.array_equal(ns, arrays['times_utc_ns']):
        raise ValueError('Noncanonical or inconsistent timestamp encoding')
    if np.any(np.diff(ns) < 0):
        raise ValueError('Nonchronological evaluation contexts')
    return arrays


def migrate(study, destination, metadata, sha):
    """Preserve every original numeric member; change timestamp storage only."""
    study, destination = Path(study), Path(destination)
    legacy = read_verified_legacy_times(study, sha)
    iso, ns = utc_strings(legacy)
    source_iso, source_ns = utc_strings(metadata.timestamp.tolist())
    if len(metadata) != 7384 or not np.array_equal(ns, source_ns):
        raise ValueError('Source timestamp population/order changed')
    if not np.array_equal(iso, source_iso) or metadata[['timestamp', 'origin']].duplicated().any():
        raise ValueError('Source context identity mismatch')
    with np.load(study / 'inputs/development_contexts.npz', allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files if k != 'times'}
    if any(a.dtype.hasobject for a in arrays.values()):
        raise ValueError('Unexpected scientific object array')
    if not np.array_equal(arrays['origins'], metadata.origin.to_numpy()):
        raise ValueError('Source grid/time join mismatch')
    if not np.array_equal(arrays['y'], metadata[['label_p05', 'label_p10', 'label_p15']].to_numpy()):
        raise ValueError('Source teacher mismatch')
    masks = np.asarray([[c == '1' for c in s] for s in metadata['mask']], bool)
    if not np.array_equal(arrays['masks'], masks):
        raise ValueError('Source mask mismatch')
    payload = dict(arrays, times=iso, times_utc_ns=ns,
                   timestamp_protocol=np.asarray(PROTOCOL),
                   timestamp_precision=np.asarray('Original whole seconds; int64 UTC nanoseconds are lossless'))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    from .checkpoint import atomic
    if destination.exists():
        raise ValueError('Refuse to overwrite a serialized artifact')
    atomic(destination, buffer.getvalue())
    loaded = load_safe_archive(destination)
    for k, a in arrays.items():
        if a.dtype != loaded[k].dtype or a.shape != loaded[k].shape or a.tobytes() != loaded[k].tobytes():
            raise ValueError('Scientific array changed: ' + k)
    local = pd.to_datetime(ns, unit='ns', utc=True).tz_convert('America/New_York')
    if not (ns % 1_000_000_000 == 0).all() or not set(local.hour) <= {0, 6, 12, 18}:
        raise ValueError('Unexpected source temporal precision/schedule')
    return dict(protocol=PROTOCOL,rows=7384,source_sha256=LEGACY_SHA256,
        corrected_sha256=sha(destination),before_dtype='object |O',after_dtype=str(iso.dtype),
        timezone='UTC',auxiliary_units='ns since Unix epoch',original_precision='seconds',
        local_calendar='America/New_York',first_utc=str(iso[0]),last_utc=str(iso[-1]),
        identical_timestamp_instants=True,identical_context_order=True,
        scientific_members_byte_identical=list(arrays),all_members_nonobject=True,
        legacy_reader='Pinned archive SHA256 plus restricted NumPy unpickler; exact string element validation',
        evaluation_loader='numpy.load(allow_pickle=False)')


@contextlib.contextmanager
def isolated_outputs(runner, directory):
    """Reuse original evaluator, isolate outputs, gate its completion manifest."""
    old_out, old_js = runner.OUT, runner.js
    def gated_json(path, value):
        path = Path(path)
        if path == Path(directory) / 'final_validation.json':
            path = path.with_name('evaluation_generated_manifest.json')
            value = dict(value, status='PENDING_INDEPENDENT_VALIDATION')
        old_js(path, value)
    runner.OUT, runner.js = Path(directory), gated_json
    try:
        yield
    finally:
        runner.OUT, runner.js = old_out, old_js


def forbidden_update(*args, **kwargs):
    raise RuntimeError('Frozen recovery prohibits optimizer/local/FedAvg updates')


class FrozenPolicy:
    """Identical forward architecture; no optimizer or training implementation."""
    train_round = step = forbidden_update

    def __init__(self, state, identity):
        from .recording17 import CONTRACT
        if (state['contract'] != CONTRACT or state['identity'] != identity
                or tuple(state['hidden']) != (64, 32)
                or state['federation_rounds'] != 500 or state['optimizer_updates'] != 500000):
            raise ValueError('Not the required final scientific checkpoint')
        weights = state['global_weights']
        shapes = [(18,64),(64,),(64,32),(32,),(32,9),(9,)]
        if [w.shape for w in weights] != shapes or any(not np.isfinite(w).all() for w in weights):
            raise ValueError('Invalid final global weights')
        import tensorflow as tf
        tf.keras.utils.set_random_seed(42)
        tf.config.experimental.enable_op_determinism()
        self.model = tf.keras.Sequential([tf.keras.layers.Input((18,)),
            tf.keras.layers.Dense(64, activation='relu', kernel_initializer='zeros'),
            tf.keras.layers.Dense(32, activation='relu', kernel_initializer='zeros'),
            tf.keras.layers.Dense(9, kernel_initializer='zeros')])
        self.model.set_weights(weights)
        self.model.trainable = False
        self._state = copy.deepcopy(state)
        self.federation_rounds = 500
        self.optimizer_updates = 500000

    def state(self):
        return copy.deepcopy(self._state)

    def logits(self, x):
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != 18 or not np.isfinite(x).all():
            raise ValueError('Public state must be finite 18D')
        return np.concatenate([self.model(x[i:i+4096], training=False).numpy()
                               for i in range(0,len(x),4096)])


def record_failure(runner, study, attempt, error, trace):
    value = dict(state='FAILED',phase='FROZEN_EVALUATION_RECOVERY',exception=type(error).__name__,
                 message=str(error),traceback=trace,checkpoint=str(Path(study)/'checkpoints/current.json'))
    runner.js(Path(attempt)/'failure.json', value)
    runner.js(Path(study)/'status.json', value)
