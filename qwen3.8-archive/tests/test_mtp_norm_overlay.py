"""CPU-only checks for isolated preparation and the actual patched canonicalizer."""
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


# Numerical control flow from the audited vendor normalizer; unrelated logging
# and docstrings are omitted. Execute the patched body without importing MLX.
NORMALIZER = '''def _normalize_ones_centered_rmsnorm_weights(model, weights):
    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return
    anchors = [
        value
        for key, value in weights.items()
        if _RMSNORM_CENTER_ANCHOR_RE.fullmatch(key)
        and isinstance(value, mx.array)
        and mx.issubdtype(value.dtype, mx.floating)
    ]
    if len(anchors) < _RMSNORM_CENTER_MIN_ANCHORS:
        return
    means = mx.stack([mx.mean(value.astype(mx.float32)) for value in anchors])
    median = mx.median(means)
    ones_vote = mx.mean((means > 0.5).astype(mx.float32))
    mx.eval(median, ones_vote)
    median_value = float(median.item())
    ones_vote_value = float(ones_vote.item())
    ones_centered = (
        ones_vote_value >= _RMSNORM_ONES_CENTERED_VOTE
        and _RMSNORM_ONES_CENTERED_MEDIAN_MIN <= median_value
        <= _RMSNORM_ONES_CENTERED_MEDIAN_MAX
    )
    zero_centered = (
        ones_vote_value <= _RMSNORM_ZERO_CENTERED_VOTE
        and _RMSNORM_ZERO_CENTERED_MEDIAN_MIN <= median_value
        <= _RMSNORM_ZERO_CENTERED_MEDIAN_MAX
    )
    if not ones_centered:
        if not zero_centered:
            logger.warning("Ambiguous centering")
        return
    target_keys = {
        f"{path}.weight"
        for path, module in named_modules()
        if isinstance(module, Qwen4ExpRMSNorm)
    }
    normalized = 0
    for key in target_keys:
        value = weights.get(key)
        if not isinstance(value, mx.array) or not mx.issubdtype(
            value.dtype, mx.floating
        ):
            continue
        residual = value.astype(mx.float32) - 1.0
        narrow = residual.astype(value.dtype)
        exact = mx.array_equal(narrow.astype(mx.float32), residual).item()
        weights[key] = narrow if exact else residual
        normalized += 1
'''


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', rounded))[0]


class CpuArray:
    """Small vector/scalar operations used by the real normalizer, no device."""
    def __init__(self, values, dtype='BF16'):
        self.scalar = not isinstance(values, list)
        values = [values] if self.scalar else values
        self.values = [bf16(x) for x in values] if dtype == 'BF16' else values
        self.dtype = dtype
        self.shape = () if self.scalar else (len(values),)

    def astype(self, dtype):
        return CpuArray(self.item() if self.scalar else self.values, dtype)

    def item(self):
        return self.values[0]

    def __add__(self, other):
        return CpuArray([x + other for x in self.values], 'F32')

    def __sub__(self, other):
        return CpuArray([x - other for x in self.values], 'F32')

    def __gt__(self, other):
        return CpuArray([x > other for x in self.values], 'BOOL')


CPU_MX = SimpleNamespace(
    array=CpuArray, float32='F32', bfloat16='BF16', floating='floating',
    issubdtype=lambda dtype, _: dtype in ['F32', 'BF16'],
    stack=lambda xs: CpuArray([x.item() for x in xs], 'F32'),
    mean=lambda x: CpuArray(statistics.fmean(x.values), 'F32'),
    median=lambda x: CpuArray(statistics.median(x.values), 'F32'),
    eval=lambda *args: None,
    array_equal=lambda a, b: CpuArray(a.values == b.values, 'BOOL'),
)


class OverlayTest(unittest.TestCase):
    def module(self):
        spec = importlib.util.find_spec('qwen_bench.mtp_norm_overlay')
        self.assertIsNotNone(spec, 'The isolated overlay preparation helper is missing')
        from qwen_bench import mtp_norm_overlay
        return mtp_norm_overlay

    def fixture(self, root):
        m = self.module()
        native = root/'native'; package = native/'lib/python3.13/site-packages/omlx'
        for relative in m.SOURCE_HASHES:
            path = package/relative; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(NORMALIZER if relative == m.PATCH_RELATIVE else '# fixture\n')
        (package/'__init__.py').write_text('OVERLAY_FIXTURE = True\n')
        (native/'bin').mkdir()
        (native/'bin/python').symlink_to(sys.executable)
        executable = native/'bin/omlx'
        executable.write_text('#!/bin/sh\nexec '+str(sys.executable)+' -c "import omlx; print(omlx.__file__)"\n')
        executable.chmod(0o755)
        source = root/'source'; source.mkdir()
        overrides = {key: {'bits':8, 'group_size':64, 'mode':'affine'}
                     for key in m.QUANT_OVERRIDE_KEYS}
        config = {'text_config': {'hidden_size':2560, 'hc_count':4,
                                 'mtp': {'existing_contract':'preserved'}},
                  'quantization': {'bits':4, 'group_size':32, **overrides},
                  'quantization_config': {'bits':4, 'group_size':32, **overrides}}
        (source/'config.json').write_text(json.dumps(config))
        header = {}; payload = bytearray()
        for key, width in m.NORM_WIDTHS.items():
            values = [-0.75, -0.328125, 0.3671875, -1.1328125, 0.001953125]
            vector = b''.join(struct.pack('<I', struct.unpack('<I', struct.pack('<f', values[i % 5]))[0])[2:]
                              for i in range(width))
            start = len(payload); payload.extend(vector)
            header[key] = {'dtype':'BF16', 'shape':[width],
                           'data_offsets':[start, len(payload)]}
        raw = json.dumps(header).encode()
        (source/'mtp.safetensors').write_bytes(struct.pack('<Q', len(raw))+raw+payload)
        (source/'tokenizer.json').write_text('{}')
        (source/'model.safetensors').symlink_to(source/'mtp.safetensors')
        (source/'repair-manifest.json').write_text('{"original_metadata":true}')
        pins = {
            'SOURCE_HASHES': {r:hashlib.sha256((package/r).read_bytes()).hexdigest() for r in m.SOURCE_HASHES},
            'SOURCE_CONFIG_SHA256':hashlib.sha256((source/'config.json').read_bytes()).hexdigest(),
            'HEAD_HEADER_SHA256':hashlib.sha256(raw).hexdigest(),
            'NORM_SHA256': {k:hashlib.sha256(payload[v['data_offsets'][0]:v['data_offsets'][1]]).hexdigest()
                           for k,v in header.items()},
        }
        return m, native, package, source, pins

    def run_prepare(self, m, native, source, root, pins):
        with patch.multiple(m, **pins):
            return m.prepare(native, source, root/'overlay', root/'view')

    def test_preparation_is_nonmutating_and_wrappers_import_copied_package(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); m,native,package,source,pins = self.fixture(root)
            originals = {str(p):p.read_bytes() for r in [package,source] for p in r.rglob('*') if p.is_file()}
            manifest = self.run_prepare(m,native,source,root,pins)
            self.assertEqual(originals, {p:Path(p).read_bytes() for p in originals})
            copied = root/'overlay/site-packages/omlx'
            self.assertFalse(any(p.is_symlink() for p in copied.rglob('*')))
            self.assertNotEqual((copied/m.PATCH_RELATIVE).read_bytes(), (package/m.PATCH_RELATIVE).read_bytes())
            config = json.loads((root/'view/config.json').read_text())
            original_config = json.loads((source/'config.json').read_text())
            self.assertEqual(config['quantization'], original_config['quantization'])
            self.assertEqual(config['quantization_config'], original_config['quantization_config'])
            self.assertEqual(config['text_config']['mtp']['existing_contract'], 'preserved')
            self.assertEqual(config['text_config']['mtp']['omlx_zero_centered_norm_keys'], list(m.NORM_WIDTHS))
            self.assertTrue((root/'view/mtp.safetensors').samefile(source/'mtp.safetensors'))
            self.assertEqual(manifest['linked_files']['mtp.safetensors']['inode'], (source/'mtp.safetensors').stat().st_ino)
            self.assertEqual(manifest['status'], 'prepared_not_inference_validated')
            for command in [[root/'overlay/bin/python', '-c', 'import omlx; print(omlx.__file__)'], [root/'overlay/bin/omlx']]:
                output = subprocess.check_output([str(x) for x in command], text=True).strip()
                self.assertEqual(output, str(copied/'__init__.py'))
            self.assertTrue((root/'overlay/norm-overlay-manifest.json').is_file())

    def test_stale_runtime_config_header_or_norm_payload_is_rejected_before_writes(self):
        for change in ['runtime','config','header','payload']:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as d:
                root = Path(d); m,native,package,source,pins = self.fixture(root)
                target = package/m.PATCH_RELATIVE if change == 'runtime' else source/('config.json' if change == 'config' else 'mtp.safetensors')
                data = bytearray(target.read_bytes())
                index = -1 if change == 'payload' else (10 if change == 'header' else 0)
                data[index] ^= 1; target.write_bytes(data)
                with self.assertRaises(ValueError): self.run_prepare(m,native,source,root,pins)
                self.assertFalse((root/'overlay').exists())
                self.assertFalse((root/'view').exists())

    def test_existing_and_overlapping_destinations_are_never_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); m,native,package,source,pins = self.fixture(root)
            (root/'overlay').mkdir(); inode = (root/'overlay').stat().st_ino
            with self.assertRaises(FileExistsError): self.run_prepare(m,native,source,root,pins)
            self.assertEqual((root/'overlay').stat().st_ino, inode)
            self.assertFalse((root/'view').exists())
            with patch.multiple(m, **pins), self.assertRaises(ValueError):
                m.prepare(native,source,source/'overlay',root/'view')
            with patch.multiple(m, **pins), self.assertRaises(ValueError):
                m.prepare(native,source,root/'new',root/'new/view')

    def test_verify_overlay_returns_paths_and_rejects_source_view_runtime_and_link_drift(self):
        for change in [None,'patched','other_copy','original','config','tensor','retarget','wrapper']:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as d:
                root = Path(d); m,native,package,source,pins = self.fixture(root)
                manifest = self.run_prepare(m,native,source,root,pins)
                self.assertTrue(hasattr(m, 'verify_overlay'), 'Read-only overlay verifier is missing')
                paths = {
                    'patched': root/'overlay/site-packages/omlx'/m.PATCH_RELATIVE,
                    'other_copy': root/'overlay/site-packages/omlx/__init__.py',
                    'original': package/'__init__.py',
                    'config': root/'view/config.json',
                    'tensor': source/'mtp.safetensors',
                    'wrapper': root/'overlay/bin/python',
                }
                if change in paths:
                    with paths[change].open('ab') as handle: handle.write(b' ')
                elif change == 'retarget':
                    replacement = root/'replacement.safetensors'
                    replacement.write_bytes((source/'mtp.safetensors').read_bytes())
                    (root/'view/mtp.safetensors').unlink()
                    (root/'view/mtp.safetensors').symlink_to(replacement)
                with patch.multiple(m, **pins):
                    if change:
                        with self.assertRaises(ValueError): m.verify_overlay(root/'overlay/norm-overlay-manifest.json')
                    else:
                        result = m.verify_overlay(root/'view/norm-overlay-manifest.json')
                        self.assertEqual(result, manifest)
                        self.assertEqual(result['overlay'], str(root/'overlay'))

    def normalizer_fixture(self, marker=True, head=True, anchor=1.0):
        m = self.module()
        scope = {'mx':CPU_MX, 'logger':logging.getLogger('norm-fixture'),
                 '_RMSNORM_CENTER_ANCHOR_RE':re.compile(r'^language_model\.model\.layers\.\d+\.attn_hyper_connection\.hc_norm\.weight$'),
                 '_RMSNORM_CENTER_MIN_ANCHORS':8,
                 '_RMSNORM_ONES_CENTERED_VOTE':0.9,
                 '_RMSNORM_ONES_CENTERED_MEDIAN_MIN':0.75,
                 '_RMSNORM_ONES_CENTERED_MEDIAN_MAX':1.5,
                 '_RMSNORM_ZERO_CENTERED_VOTE':0.1,
                 '_RMSNORM_ZERO_CENTERED_MEDIAN_MIN':-0.5,
                 '_RMSNORM_ZERO_CENTERED_MEDIAN_MAX':0.25,
                 'Qwen4ExpRMSNorm':type('Norm', (), {})}
        exec(m.patch_source(NORMALIZER), scope)
        weights = {f'language_model.model.layers.{i}.attn_hyper_connection.hc_norm.weight':CpuArray([anchor]) for i in range(8)}
        samples = [-0.75,-0.328125,0.3671875,-1.1328125,0.001953125]
        if head:
            for key,width in m.NORM_WIDTHS.items(): weights[key] = CpuArray([samples[i % 5] for i in range(width)])
        metadata = {'omlx_zero_centered_norm_keys':list(m.NORM_WIDTHS)} if marker else {}
        model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(mtp=metadata)),
                                mtp=object() if head else None,
                                named_modules=lambda: [(key[:-7],scope['Qwen4ExpRMSNorm']()) for key in weights])
        return m,scope['_normalize_ones_centered_rmsnorm_weights'],model,weights

    def test_marked_gamma_matches_mtplx_and_unmarked_behavior_is_unchanged(self):
        for marker, expected in [(True,[0.25,0.671875,1.3671875,-0.1328125,1.0]),
                                 (False,[-0.75,-0.328125,0.3671875,-1.1328125,0.001953125])]:
            with self.subTest(marker=marker):
                m,normalize,model,weights = self.normalizer_fixture(marker)
                normalize(model,weights)
                for key in m.NORM_WIDTHS:
                    gamma = (weights[key].astype('F32')+1).values
                    self.assertEqual(gamma[:5],expected)
                self.assertEqual((weights['language_model.model.layers.0.attn_hyper_connection.hc_norm.weight']+1).values,[1.0])

    def test_marked_ar_control_with_no_head_keeps_original_policy(self):
        _,normalize,model,weights = self.normalizer_fixture(head=False)
        normalize(model,weights)
        self.assertEqual((next(iter(weights.values()))+1).values,[1.0])

    def test_wrong_marker_keys_missing_norm_wrong_dtype_and_nonmatching_trunk_are_rejected(self):
        for defect in ['wrong_keys','missing','dtype','zero_trunk']:
            with self.subTest(defect=defect):
                m,normalize,model,weights = self.normalizer_fixture(anchor=0 if defect == 'zero_trunk' else 1)
                first = next(iter(m.NORM_WIDTHS))
                if defect == 'wrong_keys': model.config.text_config.mtp['omlx_zero_centered_norm_keys'] = [first,'mtp.other.weight']
                if defect == 'missing': del weights[first]
                if defect == 'dtype': weights[first] = weights[first].astype('F32')
                with self.assertRaises(ValueError): normalize(model,weights)


if __name__ == '__main__': unittest.main()
