"""Offline artifact bookkeeping; target execution is a separate deployment gate."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import select
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import jax
import numpy as np

from gpu_engine import offline_target as target


TARGET = '0' * 64
ERROR = target.OfflineTargetError


def trees():
    return jax.tree.structure((0,)), jax.tree.structure(0)


# Synthetic protocol-buffer topology with the pinned runtime's shape: an Any (field 9) holding a GPU
# topology whose device description (path 9.2.8.1) carries two maps (fields 20 and 21). No real
# hardware description is used in the repository.
def varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7f
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def scalar(number, value):
    return varint(number << 3) + varint(value)


def nested(number, payload):
    return varint(number << 3 | 2) + varint(len(payload)) + payload


def fixed32(number, raw):
    return varint(number << 3 | 5) + raw


def entry(key, a, b):
    return nested(1, scalar(1, key) + nested(2, fixed32(1, bytes([key % 7, 0, 0x80, 0x3f])) + scalar(2, a) + scalar(3, b)))


def topology(map20=((4, 64, 1), (8, 64, 1), (10, 128, 1)), map21=((2, 4, 2048), (6, 8, 1024)), order20=None, order21=None,
             kind=b'SYNTHETIC GPU', limit=1024, cores=32, type_url=b'type.googleapis.com/xla.GpuTopologyProto', extra=b''):
    order20 = range(len(map20)) if order20 is None else order20
    order21 = range(len(map21)) if order21 is None else order21
    device = (scalar(1, limit) + scalar(2, cores) + fixed32(13, b'\x01\x02\x03\x04')
              + nested(16, scalar(1, 10) + scalar(2, 3))
              + nested(20, b''.join(entry(*map20[i]) for i in order20))
              + nested(21, b''.join(entry(*map21[i]) for i in order21)) + extra)
    proto = nested(3, kind) + scalar(4, 1) + scalar(5, 1) + scalar(6, 1) + nested(8, nested(1, device))
    return scalar(1, 99) + nested(2, b'cuda') + nested(3, kind) + nested(9, nested(1, type_url) + nested(2, proto))


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void'))
        old = jax.config.jax_platforms
        jax.config.update('jax_platforms', 'cpu')
        self.addCleanup(jax.config.update, 'jax_platforms', old)

    def test_capture_requires_one_attached_gpu(self):
        with mock.patch.object(target.jax, 'devices', return_value=[]):
            with self.assertRaisesRegex(ERROR, 'one visible GPU'):
                target.capture('unused')

    def test_unsupported_runtime_rejected(self):
        with mock.patch.object(target.jax, '__version__', 'unvalidated'):
            with self.assertRaisesRegex(ERROR, 'validated JAX'):
                target.load('unused')

    def test_cpu_only_backend_required(self):
        with mock.patch.object(target.jax, 'devices', return_value=[mock.Mock(platform='gpu')]):
            with self.assertRaisesRegex(ERROR, 'CPU-only'):
                target.load('unused')

    def test_mixed_backend_rejected_before_device_query(self):
        from jax._src import xla_bridge
        backends = {'cpu': mock.Mock(platform='cpu'), 'cuda': mock.Mock(platform='gpu')}
        with mock.patch.dict(xla_bridge._backends, backends, clear=True), mock.patch.object(jax, 'devices') as devices:
            with self.assertRaisesRegex(ERROR, 'already initialized'):
                target.load('unused')
            devices.assert_not_called()

    def test_visibility_and_platform_policy_precede_device_initialization(self):
        for environment in ({'CUDA_VISIBLE_DEVICES': '0'}, {'NVIDIA_VISIBLE_DEVICES': 'all'}, {'JAX_PLATFORMS': 'cpu,cuda'}):
            with self.subTest(environment=environment), mock.patch.dict(os.environ, environment), mock.patch.object(jax, 'devices') as devices:
                with self.assertRaisesRegex(ERROR, 'invisibility'):
                    target.load('unused')
                devices.assert_not_called()

    def test_visible_device_files_reject_before_device_query(self):
        with mock.patch.object(target.os, 'listdir', return_value=['null', 'nvidia0']), mock.patch.object(jax, 'devices') as devices:
            with self.assertRaisesRegex(ERROR, 'invisibility'):
                target.load('unused')
            devices.assert_not_called()

    def test_device_enumeration_failure_refuses_before_jax_initialization(self):
        from jax._src import xla_bridge
        for failure in (PermissionError(13, 'denied'), NotADirectoryError(20, 'not a directory'), OSError(5, 'io')):
            with self.subTest(failure=type(failure).__name__), mock.patch.object(target.os, 'listdir', side_effect=failure), \
                    mock.patch.object(jax, 'devices') as devices, mock.patch.object(xla_bridge, '_discover_and_register_pjrt_plugins') as discover:
                with self.assertRaisesRegex(ERROR, 'enumeration failed') as caught:
                    target.load('unused')
                self.assertIs(caught.exception.__cause__, failure)
                devices.assert_not_called();discover.assert_not_called()
            with self.subTest(compile=type(failure).__name__), mock.patch.object(target.os, 'listdir', side_effect=failure), mock.patch.object(jax, 'jit') as jit:
                with self.assertRaisesRegex(ERROR, 'enumeration failed'):
                    target.compile(target.Target(None, None, TARGET), lambda x:x, (np.zeros(1),), 'unused', source='revision', program='program')
                jit.assert_not_called()

    def test_cpu_policy_is_rechecked_after_lowering_before_compile(self):
        from jax._src import xla_bridge
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), TARGET)
        lowered = mock.Mock()
        jitted = mock.Mock()
        def lower(*args):
            xla_bridge._backends['unexpected'] = mock.Mock(platform='gpu')
            return lowered
        jitted.lower.side_effect = lower
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(xla_bridge._backends, clear=False), mock.patch.object(jax, 'jit', return_value=jitted):
            with self.assertRaisesRegex(ERROR, 'already initialized'):
                target.compile(fake_target, lambda x:x, (np.zeros(3, dtype=np.float32),), root, source='revision', program='program')
            lowered.compile.assert_not_called()

    def test_runtime_and_target_checksum_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root/'topology.bin').write_bytes(topology())
            manifest = dict(schema=target.SCHEMA, runtime={}, topology_sha256='wrong', target_identity_sha256=target.target_identity(topology()))
            (root/'target.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ERROR, 'runtime differs'):
                target.load(root)
            manifest['runtime'] = target._runtime()
            (root/'target.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ERROR, 'checksum differs'):
                target.load(root)

    def target_files(self, root, binary=None, **extra):
        root = Path(root)
        binary = topology() if binary is None else binary
        (root/'topology.bin').write_bytes(binary)
        identity = target.target_identity(binary) if binary else '0' * 64
        manifest = dict(schema=target.SCHEMA, runtime=target._runtime(), topology_sha256=target._digest(binary),
                        target_identity_sha256=identity, **extra)
        (root/'target.json').write_bytes(target._json(manifest))
        return root, manifest

    def test_target_manifest_fields_and_types_are_exact_before_deserialization(self):
        from jax._src import xla_bridge
        import jax.experimental.topologies as topologies
        cases = {'extra': dict(extra=1), 'bool-schema': None, 'float-schema': None, 'duplicate': None, 'nan': None, 'empty-binary': None, 'missing-file': None}
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root, mock.patch.object(xla_bridge, '_discover_and_register_pjrt_plugins'), \
                    mock.patch.object(topologies, 'TopologyDescription') as description:
                root, manifest = self.target_files(root, b'' if case == 'empty-binary' else None, **(cases[case] or {}))
                text = target._json(manifest).decode()
                schema = f'"schema":{target.SCHEMA}'
                if case == 'bool-schema': text = text.replace(schema, '"schema":true')
                if case == 'float-schema': text = text.replace(schema, f'"schema":{target.SCHEMA}.0')
                if case == 'duplicate': text = text[:-1] + ',' + schema + '}'
                if case == 'nan': text = text[:-1] + ',"x":NaN}'
                (root/'target.json').write_text(text)
                if case == 'missing-file': (root/'topology.bin').unlink()
                with self.assertRaises(ERROR):
                    target.load(root)
                description.deserialize.assert_not_called()

    def test_malformed_topology_with_matching_checksum_raises_module_error(self):
        from jax._src import xla_bridge
        import jax.experimental.topologies as topologies
        native = RuntimeError('INVALID_ARGUMENT: malformed topology')
        outcomes = {'native': dict(side_effect=native), 'no-devices': dict(return_value=mock.Mock(devices=[])),
                    'two-devices': dict(return_value=mock.Mock(devices=[mock.Mock(platform='gpu')]*2)),
                    'cpu-device': dict(return_value=mock.Mock(devices=[mock.Mock(platform='cpu')])),
                    'no-attribute': dict(return_value=object())}
        for case, behavior in outcomes.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root, mock.patch.object(xla_bridge, '_discover_and_register_pjrt_plugins'), \
                    mock.patch.object(topologies, 'TopologyDescription') as description:
                description.deserialize.configure_mock(**behavior)
                root, _ = self.target_files(root)
                with self.assertRaises(ERROR) as caught:
                    target.load(root)
                description.deserialize.assert_called_once_with(topology())
                if case == 'native': self.assertIs(caught.exception.__cause__, native)

    def test_target_identity_ignores_only_map_entry_order(self):
        base = target.target_identity(topology())
        for order20, order21 in (((2, 0, 1), (1, 0)), ((1, 2, 0), (0, 1)), ((0, 1, 2), (1, 0))):
            with self.subTest(order20=order20, order21=order21):
                shuffled = topology(order20=order20, order21=order21)
                self.assertNotEqual(shuffled, topology())
                self.assertEqual(target.target_identity(shuffled), base)
        self.assertRegex(base, '^[0-9a-f]{64}$')

    def test_target_identity_changes_for_every_retained_field(self):
        base = target.target_identity(topology())
        variants = {
            'device-kind': topology(kind=b'OTHER GPU'), 'limit': topology(limit=2048), 'cores': topology(cores=33),
            'map-value': topology(map20=((4, 64, 1), (8, 64, 1), (10, 256, 1))), 'map-key': topology(map20=((4, 64, 1), (8, 64, 1), (11, 128, 1))),
            'map-entry-added': topology(map21=((2, 4, 2048), (6, 8, 1024), (9, 1, 1))), 'map-entry-removed': topology(map21=((2, 4, 2048),)),
            'unknown-field-added': topology(extra=scalar(40, 1)),
            'non-map-order': topology(extra=scalar(41, 1) + scalar(41, 2)),
            'top-level-field': topology()[:1] + varint(98) + topology()[2:],
        }
        reordered = topology(extra=scalar(41, 2) + scalar(41, 1))
        self.assertNotEqual(target.target_identity(reordered), target.target_identity(variants['non-map-order']))
        for name, binary in variants.items():
            with self.subTest(field=name):
                self.assertNotEqual(binary, topology())
                self.assertNotEqual(target.target_identity(binary), base)

    def test_target_identity_refuses_malformed_or_foreign_topologies(self):
        good = topology()
        cases = {'empty': b'', 'not-bytes': bytearray(good), 'truncated-varint': good + b'\x80',
                 'truncated-length': good[:-3], 'bad-wire-type': good + varint(50 << 3 | 3),
                 'field-zero': varint(0) + good, 'no-any': scalar(1, 99) + nested(2, b'cuda'),
                 'two-any': good + nested(9, nested(1, b'type.googleapis.com/xla.GpuTopologyProto')),
                 'foreign-type': topology(type_url=b'type.googleapis.com/xla.TpuTopologyProto'),
                 'duplicate-map-key': topology(map20=((4, 64, 1), (4, 128, 1))),
                 'map-entry-extra-field': topology(extra=nested(20, nested(1, scalar(1, 3) + scalar(5, 1)))),
                 'map-key-not-varint': topology(extra=nested(21, nested(1, nested(1, b'k'))))}
        for name, binary in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ERROR) as caught:
                    target.target_identity(binary)
                self.assertEqual(caught.exception.code, 'target')

    def test_load_requires_the_recorded_identity_and_returns_it(self):
        from jax._src import xla_bridge
        import jax.experimental.topologies as topologies
        device = mock.Mock(platform='gpu')
        with tempfile.TemporaryDirectory() as root, mock.patch.object(xla_bridge, '_discover_and_register_pjrt_plugins'), \
                mock.patch.object(topologies, 'TopologyDescription') as description, mock.patch.object(jax.sharding, 'Mesh'), \
                mock.patch.object(jax.sharding, 'NamedSharding', return_value='sharding'):
            description.deserialize.return_value = mock.Mock(devices=[device])
            root, manifest = self.target_files(root)
            self.assertEqual(target.load(root).digest, target.target_identity(topology()))
            (root/'target.json').write_bytes(target._json(dict(manifest, target_identity_sha256='1' * 64)))
            description.deserialize.reset_mock()
            with self.assertRaisesRegex(ERROR, 'identity differs'):
                target.load(root)
            description.deserialize.assert_not_called()

    def test_attached_identity_is_stable_across_reserialisations_and_sensitive_to_change(self):
        import jax.experimental.topologies as topologies
        device = mock.Mock(platform='gpu')
        captures = [topology(order20=(2, 0, 1)), topology(order21=(1, 0)), topology()]
        with mock.patch.object(jax, 'devices', return_value=[device]), mock.patch.object(topologies, 'get_attached_topology') as attached:
            attached.return_value.serialize.side_effect = captures
            digests = {target._attached_target_digest(device) for _ in captures}
            self.assertEqual(digests, {target.target_identity(topology())})
            attached.return_value.serialize.side_effect = [topology(kind=b'OTHER GPU')]
            self.assertNotEqual(target._attached_target_digest(device), target.target_identity(topology()))
            attached.return_value.serialize.side_effect = [b'not a topology']
            with self.assertRaises(ERROR) as caught:
                target._attached_target_digest(device)
            self.assertEqual(caught.exception.code, 'target')

    def test_exact_identity_required(self):
        with self.assertRaisesRegex(ERROR, 'exact source'):
            target.compile(None, None, (), 'unused', source='', program='p')

    def test_artifact_resume_and_corruption(self):
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), TARGET)
        lowered = mock.Mock()
        jitted = mock.Mock()
        jitted.lower.return_value = lowered
        def write(path, compiled):
            path.write_bytes(b'opaque executable')
        with tempfile.TemporaryDirectory() as root, mock.patch.object(target.jax, 'jit', return_value=jitted), \
                mock.patch.object(target.depthn_aot, '_write', side_effect=write):
            args = (np.zeros(3, dtype=np.float32),)
            first = target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(first['state'], 'compiled_unqualified')
            self.assertEqual(first['executable_sha256'], hashlib.sha256(b'opaque executable').hexdigest())
            again = target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(first['key'], again['key'])
            self.assertEqual(jitted.lower.call_count, 1)
            path = Path(root)/first['key']/'executable.jax'
            path.write_bytes(b'corrupt')
            target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(jitted.lower.call_count, 2)
            changed = target.compile(fake_target, lambda x:x, args, root, source='new-revision', program=('family', 3))
            self.assertNotEqual(changed['key'], first['key'])
            self.assertEqual(jitted.lower.call_count, 3)
            (Path(root)/first['key']/'manifest.json').write_text('[]')
            target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(jitted.lower.call_count, 4)

    def fixture(self, root, state='compiled_unqualified'):
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), TARGET)
        args = (np.zeros(3, dtype=np.float32),)
        identity, _ = target._identity(fake_target, args, 'revision', ('family', 3))
        key = target._digest(target._json(identity))
        folder = Path(root)/key
        folder.mkdir(exist_ok=True)
        encoded = pickle.dumps(trees(), protocol=4)
        body = len(encoded).to_bytes(8, 'big') + encoded + b'executable-original'
        data = hashlib.sha256(body).digest() + body
        (folder/'executable.jax').write_bytes(data)
        manifest = dict(identity=identity, key=key, state=state, executable_sha256=target._digest(data))
        (folder/'manifest.json').write_bytes(target._json(manifest))
        return fake_target, args, identity, manifest, folder, data

    def test_reader_rejects_manifest_key_identity_bytes_runtime_and_target_before_pickle(self):
        for case in ('key', 'identity', 'substitution', 'runtime', 'target', 'state', 'non-object'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, data = self.fixture(root)
                expected = json.loads(target._json(identity))
                if case == 'key':manifest['key'] = 'wrong'
                if case == 'identity':manifest['identity'] = dict(identity, source='different')
                if case == 'substitution':
                    body = data[32:-len(b'executable-original')] + b'another-valid-executable'
                    (folder/'executable.jax').write_bytes(hashlib.sha256(body).digest()+body)
                if case == 'runtime':
                    expected['runtime'] = dict(expected['runtime'], python='different')
                    manifest['identity'] = expected
                    new_key = target._digest(target._json(expected))
                    new_folder = Path(root)/new_key
                    folder.rename(new_folder);folder=new_folder;manifest['key']=new_key
                if case == 'state':manifest['state'] = 'writing'
                (folder/'manifest.json').write_bytes(target._json([] if case == 'non-object' else manifest))
                with mock.patch.object(target, '_attached_target_digest', return_value='1'*64 if case=='target' else TARGET), mock.patch.object(target.pickle, 'loads') as unpickle:
                    with self.assertRaises(ERROR):
                        target.read_executable(root, expected_identity=expected, device=mock.Mock(), qualification_only=True)
                    unpickle.assert_not_called()

    def test_expected_identity_requires_every_field_and_current_schema_before_io(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, _, _ = self.fixture(root)
            invalid = [{k:v for k,v in identity.items() if k != missing} for missing in identity]
            invalid += [dict(identity, schema=1), dict(identity, legacy=True), dict(identity, schema=2.0), dict(identity, schema=True),
                        dict(identity, signature=None), dict(identity, config=None), dict(identity, program=None), dict(identity, program=[]),
                        dict(identity, source=1), dict(identity, target_sha256='target'), dict(identity, runtime=dict(identity['runtime'], extra='x')),
                        dict(identity, signature=[identity['signature'][0], [list(identity['signature'][1][0]) + ['extra']]]),
                        dict(identity, signature=[identity['signature'][0], [[[True], 'float32', False, None]]]),
                        dict(identity, signature=[identity['signature'][0], [[[3], 'float32', 0, None]]]),
                        dict(identity, config=identity['config'][:-1]), dict(identity, config=list(identity['config'][:7]) + [True] + list(identity['config'][8:])),
                        dict(identity, program=float('nan')), dict(identity, program={1: 'non-string key'}), dict(identity, program=object())]
            for expected in invalid:
                with self.subTest(expected=repr(expected)[:120]), mock.patch.object(Path, 'read_bytes') as read:
                    with self.assertRaisesRegex(ERROR, 'expected identity'):
                        target.read_executable(root, expected_identity=expected, device=mock.Mock())
                    read.assert_not_called()

    def test_missing_manifest_fields_reject_before_unpickle(self):
        for missing in ('identity', 'key', 'state', 'executable_sha256'):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, _ = self.fixture(root)
                del manifest[missing]
                (folder/'manifest.json').write_bytes(target._json(manifest))
                with mock.patch.object(target.pickle, 'loads') as unpickle:
                    with self.assertRaises(ERROR):
                        target.read_executable(root, expected_identity=identity, device=mock.Mock(), qualification_only=True)
                    unpickle.assert_not_called()

    def write_manifest(self, folder, text):
        (folder/'manifest.json').write_text(text)

    def test_recorded_identity_compared_by_canonical_bytes_and_strict_types(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, manifest, folder, data = self.fixture(root)
            expected = dict(identity, program=['family', 1])
            key = target._digest(target._json(expected))
            other = Path(root)/key
            other.mkdir()
            (other/'executable.jax').write_bytes(data)
            recorded_cases = {'bool-for-int': dict(expected, program=['family', True]), 'float-for-int': dict(expected, program=['family', 1.0]),
                              'extra-field': dict(expected, extra='x'), 'null-signature': dict(expected, signature=None),
                              'int-for-bool': dict(expected, signature=[expected['signature'][0], [[[3], 'float32', 0, None]]])}
            for case, recorded in recorded_cases.items():
                with self.subTest(case=case), mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.pickle, 'loads') as unpickle:
                    self.write_manifest(other, target._json(dict(manifest, identity=recorded, key=key)).decode())
                    self.assertEqual(recorded == expected, case in ('bool-for-int', 'float-for-int', 'int-for-bool'))
                    with self.assertRaisesRegex(ERROR, 'mismatched executable manifest'):
                        target.read_executable(root, expected_identity=expected, device=mock.Mock(), qualification_only=True)
                    unpickle.assert_not_called()

    def test_manifest_fields_types_and_json_are_strict(self):
        cases = ('extra', 'bool-state', 'short-hash', 'string-timing', 'negative-timing', 'duplicate', 'nan', 'missing-file', 'missing-executable',
                 'huge-int-timing', 'huge-int-lower', 'bool-timing', 'inf-timing', 'negative-float-timing', 'oversized-float-timing',
                 'giant-literal-timing', 'bool-key', 'int-state')
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, _ = self.fixture(root)
                if case == 'extra': manifest['extra'] = 1
                if case == 'bool-state': manifest['state'] = True
                if case == 'short-hash': manifest['executable_sha256'] = manifest['executable_sha256'][:10]
                if case == 'string-timing': manifest['compile_seconds'] = '1'
                if case == 'negative-timing': manifest['compile_seconds'] = -1
                if case == 'huge-int-timing': manifest['compile_seconds'] = 10**309
                if case == 'huge-int-lower': manifest['lower_seconds'] = 10**400
                if case == 'bool-timing': manifest['compile_seconds'] = True
                if case == 'negative-float-timing': manifest['lower_seconds'] = -0.5
                if case == 'oversized-float-timing': manifest['lower_seconds'] = 1e300
                if case == 'bool-key': manifest['key'] = True
                if case == 'int-state': manifest['state'] = 2
                text = target._json(manifest).decode()
                if case == 'duplicate': text = text[:-1] + ',"state":"qualified"}'
                if case == 'nan': text = text[:-1] + ',"compile_seconds":NaN}'
                if case == 'inf-timing': text = text[:-1] + ',"compile_seconds":1e400}'
                if case == 'giant-literal-timing': text = text[:-1] + ',"compile_seconds":' + '9' * 5000 + '}'
                self.write_manifest(folder, text)
                if case == 'missing-file': (folder/'manifest.json').unlink()
                if case == 'missing-executable': (folder/'executable.jax').unlink()
                with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.pickle, 'loads') as unpickle:
                    with self.assertRaises(ERROR):
                        target.read_executable(root, expected_identity=identity, device=mock.Mock(), qualification_only=True)
                    unpickle.assert_not_called()

    @staticmethod
    def nested(depth, leaf='x'):
        value = leaf
        for _ in range(depth):
            value = [value]
        return value

    def test_unserialisable_or_deep_expected_identity_is_one_identity_refusal(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, _, _ = self.fixture(root)
            deep_dict = 'x'
            for _ in range(5000):
                deep_dict = {'k': deep_dict}
            cases = {'huge-schema': dict(identity, schema=10**5000), 'huge-program': dict(identity, program=['family', 10**5000]),
                     'deep-list': dict(identity, program=self.nested(100000)), 'deep-dict': dict(identity, program=deep_dict),
                     'deep-signature': dict(identity, signature=[self.nested(5000), identity['signature'][1]])}
            for case, expected in cases.items():
                with self.subTest(case=case), mock.patch.object(Path, 'read_bytes') as read, mock.patch.object(target, '_attached_target_digest') as attached:
                    with self.assertRaises(ERROR) as caught:
                        target.read_executable(root, expected_identity=expected, device=mock.Mock())
                    self.assertEqual(caught.exception.code, 'identity')
                    read.assert_not_called();attached.assert_not_called()

    def test_producer_identity_with_unserialisable_program_refuses_before_lowering(self):
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), TARGET)
        for program in (['family', 10**5000], self.nested(100000)):
            with self.subTest(program=type(program).__name__), tempfile.TemporaryDirectory() as root, mock.patch.object(jax, 'jit') as jit:
                with self.assertRaises(ERROR) as caught:
                    target.compile(fake_target, lambda x:x, (np.zeros(3, dtype=np.float32),), root, source='revision', program=program)
                self.assertEqual(caught.exception.code, 'identity')
                jit.assert_not_called()
                self.assertEqual(list(Path(root).iterdir()), [])

    def test_deep_or_huge_recorded_manifest_is_a_module_refusal(self):
        for case in ('deep-identity', 'deep-top-level', 'huge-literal-identity'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, _ = self.fixture(root)
                text = target._json(dict(manifest, identity=None)).decode()
                if case == 'deep-identity': text = text.replace('"identity":null', '"identity":' + '[' * 100000 + ']' * 100000)
                if case == 'deep-top-level': text = '[' * 100000 + ']' * 100000
                if case == 'huge-literal-identity': text = text.replace('"identity":null', '"identity":{"schema":' + '9' * 5000 + '}')
                self.write_manifest(folder, text)
                with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.pickle, 'loads') as unpickle:
                    with self.assertRaises(ERROR) as caught:
                        target.read_executable(root, expected_identity=identity, device=mock.Mock(), qualification_only=True)
                    self.assertIn(caught.exception.code, ('malformed', 'manifest'))
                    unpickle.assert_not_called()

    def test_refusal_codes_are_stable_and_policy_codes_pass_through_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, folder, _ = self.fixture(root, state='qualified')
            policy = ERROR('one GPU required', code='policy')
            with mock.patch.object(target, '_attached_target_digest', side_effect=policy):
                with self.assertRaises(ERROR) as caught:
                    target.read_executable(root, expected_identity=identity, device=mock.Mock())
                self.assertIs(caught.exception, policy)
            with mock.patch.object(target, '_attached_target_digest', return_value='1' * 64):
                with self.assertRaises(ERROR) as caught:
                    target.read_executable(root, expected_identity=identity, device=mock.Mock())
                self.assertEqual(caught.exception.code, 'target')
            (folder/'executable.jax').unlink()
            with self.assertRaises(ERROR) as caught:
                target.read_executable(root, expected_identity=identity, device=mock.Mock())
            self.assertEqual(caught.exception.code, 'unavailable')
        with self.assertRaises(ValueError):
            ERROR('message', code='not-a-code')
        self.assertTrue({'runtime', 'policy', 'identity', 'malformed', 'unavailable', 'target', 'manifest', 'unqualified', 'envelope', 'load'} <= target.ERROR_CODES)

    def test_validation_translation_never_wraps_lowering_or_backend_compile(self):
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), TARGET)
        args = (np.zeros(3, dtype=np.float32),)
        lower_failure = ValueError('lowering failed')
        compile_failure = TypeError('backend compile failed')
        for stage, failure in (('lower', lower_failure), ('compile', compile_failure)):
            jitted = mock.Mock()
            if stage == 'lower': jitted.lower.side_effect = failure
            else: jitted.lower.return_value.compile.side_effect = failure
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as root, mock.patch.object(jax, 'jit', return_value=jitted):
                with self.assertRaises(type(failure)) as caught:
                    target.compile(fake_target, lambda x:x, args, root, source='revision', program='program')
                self.assertIs(caught.exception, failure)
                self.assertNotIsInstance(caught.exception, ERROR)

    def test_valid_integer_and_float_timings_are_accepted(self):
        for timings in (dict(lower_seconds=0, compile_seconds=3224), dict(lower_seconds=963.637, compile_seconds=10**9)):
            with self.subTest(timings=timings), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, _ = self.fixture(root)
                self.write_manifest(folder, target._json(dict(manifest, **timings)).decode())
                checked, _ = target._checked(root, identity)
                self.assertEqual(checked['compile_seconds'], timings['compile_seconds'])

    def test_numeric_identity_fields_reject_huge_bool_negative_and_non_finite_without_native_errors(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, _, _ = self.fixture(root)
            signature, config = identity['signature'], identity['config']
            aval = signature[1][0]
            def with_dims(dims):
                return dict(identity, signature=[signature[0], [[dims] + aval[1:]]])
            def with_device(value):
                return dict(identity, config=config[:7] + [value] + config[8:])
            invalid = [dict(identity, schema=10**309), dict(identity, schema=-2), dict(identity, schema=2.0), dict(identity, schema=True),
                       with_dims([-1]), with_dims([True]), with_dims([3.0]), with_dims([float('inf')]),
                       with_device(-1), with_device(True), with_device(0.0), with_device(float('nan')),
                       dict(identity, program=['family', float('inf')]), dict(identity, program=['family', float('nan')])]
            for expected in invalid:
                with self.subTest(expected=repr(expected)[:100]), mock.patch.object(Path, 'read_bytes') as read:
                    with self.assertRaisesRegex(ERROR, 'expected identity'):
                        target.read_executable(root, expected_identity=expected, device=mock.Mock())
                    read.assert_not_called()
            # Huge exact integers are compared exactly, never converted: a mismatch, not a native error.
            for expected in (with_dims([10**309]), with_device(10**309), dict(identity, program=['family', 10**309])):
                with self.subTest(huge=repr(expected)[:60]):
                    with self.assertRaisesRegex(ERROR, 'manifest is unavailable'):
                        target.read_executable(root, expected_identity=expected, device=mock.Mock())

    def test_malformed_envelopes_reject_before_unpickle(self):
        for case in ('short', 'checksum', 'empty-tree', 'oversized-tree', 'empty-executable', 'tree-at-boundary'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, data = self.fixture(root, state='qualified')
                if case == 'short':data = b'short'
                if case == 'checksum':data = b'!'*32 + data[32:]
                if case in ('empty-tree', 'oversized-tree'):
                    body = (0 if case == 'empty-tree' else 4096).to_bytes(8, 'big') + b'executable'
                    data = hashlib.sha256(body).digest() + body
                if case in ('empty-executable', 'tree-at-boundary'):
                    encoded = pickle.dumps(trees(), protocol=4) if case == 'empty-executable' else b'x'
                    body = len(encoded).to_bytes(8, 'big') + encoded
                    data = hashlib.sha256(body).digest() + body
                manifest['executable_sha256'] = target._digest(data)
                (folder/'manifest.json').write_bytes(target._json(manifest))
                (folder/'executable.jax').write_bytes(data)
                with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.pickle, 'loads') as unpickle:
                    with self.assertRaises(ERROR):
                        target.read_executable(root, expected_identity=identity, device=mock.Mock())
                    unpickle.assert_not_called()

    def test_malformed_tree_metadata_raises_module_error_before_native_load(self):
        for case, encoded in (('garbage', b'\x80not-a-pickle'), ('not-trees', pickle.dumps(('in', 'out'), protocol=4)),
                              ('one-tree', pickle.dumps((jax.tree.structure(0),), protocol=4)), ('list', pickle.dumps(list(trees()), protocol=4))):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root:
                _, _, identity, manifest, folder, _ = self.fixture(root, state='qualified')
                body = len(encoded).to_bytes(8, 'big') + encoded + b'executable'
                data = hashlib.sha256(body).digest() + body
                manifest['executable_sha256'] = target._digest(data)
                (folder/'manifest.json').write_bytes(target._json(manifest))
                (folder/'executable.jax').write_bytes(data)
                with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), \
                        mock.patch.object(target.depthn_aot.serialize_executable, 'deserialize_and_load') as deserialize, mock.patch.object(jax, 'jit') as jit:
                    with self.assertRaisesRegex(ERROR, 'tree metadata'):
                        target.read_executable(root, expected_identity=identity, device=mock.Mock())
                    deserialize.assert_not_called();jit.assert_not_called()

    def test_native_load_failure_never_falls_back_to_compilation(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, _, _ = self.fixture(root, state='qualified')
            failure = RuntimeError('INVALID_ARGUMENT: native executable rejected')
            with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.depthn_aot.serialize_executable, 'deserialize_and_load', side_effect=failure) as deserialize, mock.patch.object(jax, 'jit') as jit:
                with self.assertRaisesRegex(ERROR, 'could not be loaded') as caught:
                    target.read_executable(root, expected_identity=identity, device=mock.Mock())
                self.assertIs(caught.exception.__cause__, failure)
                deserialize.assert_called_once()
                jit.assert_not_called()

    def test_native_calling_convention_drift_is_not_retried(self):
        calls = []
        def changed(serialized, in_tree, out_tree, backend, execution_devices, /):
            calls.append(serialized)
            return 'must not accept a changed calling convention'
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, _, _ = self.fixture(root, state='qualified')
            with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.depthn_aot.serialize_executable, 'deserialize_and_load', changed), mock.patch.object(jax, 'jit') as jit:
                with self.assertRaisesRegex(ERROR, 'could not be loaded') as caught:
                    target.read_executable(root, expected_identity=identity, device=mock.Mock())
                self.assertIsInstance(caught.exception.__cause__, TypeError)
                self.assertEqual(calls, [])
                jit.assert_not_called()

    def test_invalid_private_backend_registry_fails_before_device_query(self):
        from jax._src import xla_bridge
        with mock.patch.object(xla_bridge, '_backends', None), mock.patch.object(jax, 'devices') as devices:
            with self.assertRaisesRegex(ERROR, 'registry'):
                target.load('unused')
            devices.assert_not_called()

    def test_unqualified_is_denied_by_default_and_testing_does_not_promote(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, folder, _ = self.fixture(root)
            with mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.pickle, 'loads', return_value=trees()) as unpickle, mock.patch.object(target.depthn_aot.serialize_executable, 'deserialize_and_load', return_value='loaded') as deserialize:
                with self.assertRaisesRegex(ERROR, 'not been qualified'):
                    target.read_executable(root, expected_identity=identity, device=mock.Mock())
                unpickle.assert_not_called()
                loaded = target.read_executable(root, expected_identity=identity, device=mock.Mock(), qualification_only=True)
                self.assertEqual(loaded, 'loaded')
                self.assertEqual(bytes(deserialize.call_args.args[0]), b'executable-original')
                self.assertEqual(json.loads((folder/'manifest.json').read_text())['state'], 'compiled_unqualified')

    def test_reader_uses_verified_bytes_not_reopened_path(self):
        with tempfile.TemporaryDirectory() as root:
            _, _, identity, _, folder, _ = self.fixture(root, state='qualified')
            checked = target._checked
            def checked_then_replace(*args):
                result = checked(*args)
                (folder/'executable.jax').write_bytes(b'replaced-after-verification')
                return result
            with mock.patch.object(target, '_checked', side_effect=checked_then_replace), mock.patch.object(target, '_attached_target_digest', return_value=TARGET), mock.patch.object(target.depthn_aot.serialize_executable, 'deserialize_and_load') as deserialize:
                target.read_executable(root, expected_identity=identity, device=mock.Mock())
                self.assertEqual(bytes(deserialize.call_args.args[0]), b'executable-original')

    def test_competing_process_refused_then_reuse_rechecked_under_lock(self):
        with tempfile.TemporaryDirectory() as root:
            fake_target, args, _, manifest, folder, _ = self.fixture(root)
            script = "import fcntl,sys; f=open(sys.argv[1],'a+b'); fcntl.flock(f,fcntl.LOCK_EX); print('ready',flush=True); sys.stdin.readline()"
            child = subprocess.Popen([sys.executable, '-c', script, str(folder/'.producer.lock')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                self.assertTrue(select.select([child.stdout], [], [], 5)[0], 'lock helper did not start')
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                with mock.patch.object(jax, 'jit') as jit:
                    with self.assertRaisesRegex(RuntimeError, 'already active'):
                        target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
                    jit.assert_not_called()
                child.stdin.write('\n');child.stdin.flush();child.wait(timeout=5)
                with mock.patch.object(jax, 'jit') as jit:
                    reused = target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
                    self.assertEqual(reused['key'], manifest['key']);jit.assert_not_called()
            finally:
                if child.poll() is None:child.kill();child.wait()
                child.stdin.close();child.stdout.close()

    def test_interruption_between_executable_and_manifest_rebuilds(self):
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), TARGET)
        jitted=mock.Mock();atomic=target._atomic
        def interrupt(path, data):
            if json.loads(data).get('state')=='compiled_unqualified':raise OSError('interrupted publication')
            atomic(path,data)
        def write(path, compiled):path.write_bytes(b'opaque executable')
        with tempfile.TemporaryDirectory() as root, mock.patch.object(jax, 'jit', return_value=jitted), mock.patch.object(target.depthn_aot, '_write', side_effect=write):
            args=(np.zeros(3,dtype=np.float32),)
            with mock.patch.object(target, '_atomic', side_effect=interrupt), self.assertRaisesRegex(OSError, 'interrupted'):
                target.compile(fake_target, lambda x:x, args, root, source='revision', program='program')
            incomplete = next(Path(root).glob('*/manifest.json'))
            self.assertEqual(json.loads(incomplete.read_text())['state'], 'writing')
            result=target.compile(fake_target, lambda x:x, args, root, source='revision', program='program')
            self.assertEqual(result['state'], 'compiled_unqualified')
            self.assertEqual(jitted.lower.call_count, 2)

    def test_atomic_write_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'nested'/'receipt.json'
            target._atomic(path, b'first')
            target._atomic(path, b'second')
            self.assertEqual(path.read_bytes(), b'second')
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
