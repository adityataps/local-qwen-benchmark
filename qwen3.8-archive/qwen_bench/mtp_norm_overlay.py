"""Prepare a pinned, isolated oMLX norm-repair overlay; never load a model."""
from datetime import datetime, timezone
import copy
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import struct
import tempfile

from .mtp_repair import read_header


PATCH_RELATIVE = 'patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qwen4_exp.py'
SOURCE_HASHES = {
    PATCH_RELATIVE: 'abe82c4ebde338989bb1e4f1ef9d89faf410b20f925dd4cfb20bae1c0165367a',
    'patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py': '65704a21e611ad0c69c38524ec5f0b4e4292a3f9a87b10aee3cdc7cdd5623e9e',
    'patches/mlx_lm_mtp/batch_generator.py': '8b2a6ce941c1055ea4408ba9318bb7b136302548f6d59ce3a722a3c0628929b8',
    'patches/mlx_lm_mtp/prompt_priming.py': '0806248893f0d5339453fc27e5293a1e7fe5f930130d25d2c4e61f4f0ba39894',
}
SOURCE_CONFIG_SHA256 = '9cedb5000b318edb9e09d7baead801d5910117a4765f643e71c40d30225db380'
HEAD_HEADER_SHA256 = '8e672f163e3c288f0c8cd968799ef15f16dc3ce822dc572693bf870b64079b91'
NORM_WIDTHS = {'mtp.pre_fc_norm_embedding.weight': 2560, 'mtp.pre_fc_norm_hidden.weight': 10240}
NORM_SHA256 = {
    'mtp.pre_fc_norm_embedding.weight': '04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86',
    'mtp.pre_fc_norm_hidden.weight': 'b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d',
}
QUANT_OVERRIDE_KEYS = (
    'mtp.layers.0.mlp.gate',
    'mtp.layers.0.mlp.shared_expert.down_proj',
    'mtp.layers.0.mlp.shared_expert.gate_proj',
    'mtp.layers.0.mlp.shared_expert.up_proj',
    'mtp.layers.0.mlp.shared_expert_gate',
    'mtp.layers.0.self_attn.indexer.index_qk_proj',
)
MARKER = 'omlx_zero_centered_norm_keys'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# This function is inserted into the copied vendor module, so it uses that
# module's existing mx import. The AR control has no attached head and retains
# the original trunk normalization policy even when its view carries metadata.
_RUNTIME_DECLARATION = '''def _omlx_declared_zero_centered_norms(model, weights):
    metadata = getattr(model.config.text_config, "mtp", None)
    if metadata is None:
        return set()
    if not isinstance(metadata, dict):
        raise ValueError("MTP convention metadata must be a dictionary")
    keys = metadata.get("omlx_zero_centered_norm_keys")
    if keys is None:
        return set()
    widths = {"mtp.pre_fc_norm_embedding.weight": 2560,
              "mtp.pre_fc_norm_hidden.weight": 10240}
    if not isinstance(keys, list) or len(keys) != 2 or set(keys) != set(widths):
        raise ValueError("MTP norm convention must declare exactly both pre-FC norms")
    if getattr(model, "mtp", None) is None:
        return set()
    for key, width in widths.items():
        value = weights.get(key)
        if not isinstance(value, mx.array) or value.dtype != mx.bfloat16 or value.shape != (width,):
            raise ValueError("Declared MTP input norm must have the pinned BF16 vector layout: " + key)
    return set(widths)


'''


def patch_source(source):
    """Apply unique insertions to the separately hash-verified vendor file."""
    replacements = [
        ('def _normalize_ones_centered_rmsnorm_weights(model, weights):',
         _RUNTIME_DECLARATION + 'def _normalize_ones_centered_rmsnorm_weights(model, weights):'),
        ('    named_modules = getattr(model, "named_modules", None)',
         '    declared_zero_centered = _omlx_declared_zero_centered_norms(model, weights)\n'
         '    named_modules = getattr(model, "named_modules", None)'),
        ('    if len(anchors) < _RMSNORM_CENTER_MIN_ANCHORS:\n',
         '    if len(anchors) < _RMSNORM_CENTER_MIN_ANCHORS:\n'
         '        if declared_zero_centered:\n'
         '            raise ValueError("Marked MTP norms require pinned ones-centered trunk anchors")\n'),
        ('    if not ones_centered:\n',
         '    if not ones_centered:\n'
         '        if declared_zero_centered:\n'
         '            raise ValueError("Marked MTP norms require a ones-centered trunk")\n'),
        ('        residual = value.astype(mx.float32) - 1.0\n',
         '        if key in declared_zero_centered:\n'
         '            # Match MTPLX attach_mtp, including the BF16 gamma rounding.\n'
         '            value = (value.astype(mx.float32) + 1.0).astype(value.dtype)\n'
         '        residual = value.astype(mx.float32) - 1.0\n'),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError('Vendor canonicalizer differs from the audited patch shape')
        source = source.replace(old, new, 1)
    compile(source, '<isolated-qwen4-norm-overlay>', 'exec')
    return source


def _marked_config(original):
    config = copy.deepcopy(original)
    metadata = config['text_config'].get('mtp')
    if metadata is None:
        metadata = {}; config['text_config']['mtp'] = metadata
    if not isinstance(metadata, dict):
        raise ValueError('MTP metadata must be a dictionary')
    if MARKER in metadata and metadata[MARKER] != list(NORM_WIDTHS):
        raise ValueError('Unexpected existing MTP norm convention')
    metadata[MARKER] = list(NORM_WIDTHS)
    expected = {'bits':8, 'group_size':64, 'mode':'affine'}
    for section in ['quantization', 'quantization_config']:
        if any(config.get(section, {}).get(key) != expected for key in QUANT_OVERRIDE_KEYS):
            raise ValueError('Source view is missing an approved mixed-precision override')
    return config


def _validate(native, source):
    package = native/'lib/python3.13/site-packages/omlx'
    for executable in ['python', 'omlx']:
        if not (native/'bin'/executable).is_file():
            raise ValueError('Incomplete original native environment')
    for relative, expected in SOURCE_HASHES.items():
        if digest(package/relative) != expected:
            raise ValueError('Installed native source fingerprint changed: ' + relative)
    if digest(source/'config.json') != SOURCE_CONFIG_SHA256:
        raise ValueError('Repaired source config fingerprint changed')
    config = _marked_config(json.loads((source/'config.json').read_text()))
    header, header_hash = read_header(source/'mtp.safetensors')
    if header_hash != HEAD_HEADER_SHA256:
        raise ValueError('MTP safetensors header fingerprint changed')
    with (source/'mtp.safetensors').open('rb') as handle:
        header_length = struct.unpack('<Q', handle.read(8))[0]
        for key, width in NORM_WIDTHS.items():
            tensor = header.get(key, {})
            if tensor.get('dtype') != 'BF16' or tensor.get('shape') != [width]:
                raise ValueError('Unexpected MTP input norm layout: ' + key)
            start, end = tensor['data_offsets']
            handle.seek(8 + header_length + start)
            if hashlib.sha256(handle.read(end-start)).hexdigest() != NORM_SHA256[key]:
                raise ValueError('MTP input norm fingerprint changed: ' + key)
    return package, config


def _wrapper(executable, site_packages):
    return ('#!/bin/sh\n'
            'export PYTHONDONTWRITEBYTECODE=1\n'
            'PYTHONPATH=' + shlex.quote(str(site_packages)) + '${PYTHONPATH:+:$PYTHONPATH}\n'
            'export PYTHONPATH\nexec ' + shlex.quote(str(executable)) + ' "$@"\n')


def _tree_hashes(root):
    files = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if '__pycache__' in relative.parts or path.suffix in ['.pyc', '.pyo']:
            continue
        if path.is_symlink():
            # Original package links are dereferenced while copying. Record
            # their file bytes too, but copied runtime trees must be link-free.
            if not path.is_file():
                raise ValueError('Runtime package contains a directory symlink')
        if path.is_file(): files[str(relative)] = digest(path)
    return files


def _identity(path):
    stat = path.stat()
    return {'source':str(path), 'size_bytes':stat.st_size, 'device':stat.st_dev,
            'inode':stat.st_ino, 'mtime_ns':stat.st_mtime_ns}


def verify_overlay(manifest_path):
    """Read-only preflight: verify runtime bytes, config, sources and tensor links.

    Hash only runtime code, the small config/header/input norms and launchers;
    unchanged model payloads are checked by path/device/inode/size/mtime.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'prepared_not_inference_validated':
        raise ValueError('Unexpected overlay manifest status')
    native = Path(manifest['native_venv'])
    source = Path(manifest['source_view'])
    overlay = Path(manifest['overlay'])
    view = Path(manifest['model_view'])
    if manifest_path.name != 'norm-overlay-manifest.json' or manifest_path.parent not in [overlay.resolve(), view.resolve()]:
        raise ValueError('Manifest is not in its declared overlay/view')
    for root in [overlay, view]:
        if json.loads((root/'norm-overlay-manifest.json').read_text()) != manifest:
            raise ValueError('Overlay/view manifests disagree')
    package, config = _validate(native, source)
    if manifest.get('pinned_source_files_sha256') != SOURCE_HASHES:
        raise ValueError('Manifest does not match audited runtime fingerprints')
    if _tree_hashes(package) != manifest['source_files_sha256']:
        raise ValueError('Original native runtime sources changed')
    copied = overlay/'site-packages/omlx'
    if any(path.is_symlink() for path in copied.rglob('*')):
        raise ValueError('Copied runtime contains a symlink')
    if _tree_hashes(copied) != manifest['copied_files_sha256']:
        raise ValueError('Copied overlay runtime sources changed')
    expected_patch = hashlib.sha256(patch_source((package/PATCH_RELATIVE).read_text()).encode()).hexdigest()
    if manifest['patched_source_sha256'] != expected_patch or digest(copied/PATCH_RELATIVE) != expected_patch:
        raise ValueError('Patched runtime does not match the audited transformation')
    for name in ['python', 'omlx']:
        if digest(native/'bin'/name) != manifest['original_launchers_sha256'][name]:
            raise ValueError('Original runtime launcher changed')
        if digest(overlay/'bin'/name) != manifest['wrappers_sha256'][name]:
            raise ValueError('Overlay runtime wrapper changed')
    expected_config = hashlib.sha256((json.dumps(config, indent=2)+'\n').encode()).hexdigest()
    if manifest['config_sha256'] != expected_config or digest(view/'config.json') != expected_config:
        raise ValueError('Norm model view config changed')
    if manifest['source_config_sha256'] != SOURCE_CONFIG_SHA256 or manifest['mtp_header_sha256'] != HEAD_HEADER_SHA256 or manifest['norm_vectors_sha256'] != NORM_SHA256:
        raise ValueError('Manifest model fingerprints differ from the audited inputs')
    linked = manifest['linked_files']
    if {p.name for p in view.iterdir()} != set(linked) | {'config.json','norm-overlay-manifest.json'}:
        raise ValueError('Norm model view entries changed')
    if {p.name for p in source.iterdir()} != set(linked) | {'config.json'}:
        raise ValueError('Original repaired model entries changed')
    for name, recorded in linked.items():
        target = Path(recorded['source'])
        link = view/name
        if not link.is_symlink() or link.resolve(strict=True) != target or (source/name).resolve(strict=True) != target:
            raise ValueError('Model view tensor/file link changed: ' + name)
        if _identity(target) != recorded:
            raise ValueError('Linked tensor/file identity changed: ' + name)
    return manifest


def prepare(native_venv, source_view, overlay, model_view):
    """Prepare two new destinations, publishing only after validation succeeds."""
    native = Path(native_venv).expanduser().resolve()
    source = Path(source_view).expanduser().resolve()
    overlay = Path(overlay).expanduser().absolute()
    view = Path(model_view).expanduser().absolute()
    destinations = [overlay, view]
    for destination in destinations:
        resolved = destination.resolve()
        for protected in [native, source]:
            if resolved == protected or protected in resolved.parents or resolved in protected.parents:
                raise ValueError('Destinations must be outside both original source trees')
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
    a, b = [path.resolve() for path in destinations]
    if a == b or a in b.parents or b in a.parents:
        raise ValueError('Overlay and model view destinations must not overlap')
    package, config = _validate(native, source)
    source_files = _tree_hashes(package)
    original_launchers = {name:digest(native/'bin'/name) for name in ['python','omlx']}
    patched = patch_source((package/PATCH_RELATIVE).read_text())
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
    staging = []
    published = []
    try:
        for destination in destinations:
            staging.append(Path(tempfile.mkdtemp(prefix='.mtp-norm-', dir=destination.parent)))
        runtime_stage, view_stage = staging
        copied = runtime_stage/'site-packages/omlx'
        shutil.copytree(package, copied, symlinks=False,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
        for relative, expected in SOURCE_HASHES.items():
            if digest(copied/relative) != expected:
                raise ValueError('Native source changed during copy: ' + relative)
        (copied/PATCH_RELATIVE).write_text(patched)
        (runtime_stage/'bin').mkdir()
        for name in ['python', 'omlx']:
            wrapper = runtime_stage/'bin'/name
            wrapper.write_text(_wrapper(native/'bin'/name, overlay/'site-packages'))
            wrapper.chmod(0o755)
        linked = {}
        for entry in sorted(source.iterdir()):
            if entry.name == 'config.json':
                continue
            if entry.name == 'norm-overlay-manifest.json':
                raise ValueError('Source is already a norm-overlay view')
            target = entry.resolve(strict=True)
            (view_stage/entry.name).symlink_to(target, target_is_directory=target.is_dir())
            linked[entry.name] = _identity(target)
        (view_stage/'config.json').write_text(json.dumps(config, indent=2)+'\n')
        _validate(native, source)  # Detect drift before publishing either result.
        for item in linked.values():
            if _identity(Path(item['source'])) != item:
                raise ValueError('Linked source identity changed during preparation')
        if _tree_hashes(package) != source_files:
            raise ValueError('Native source changed during preparation')
        if any(digest(native/'bin'/name) != expected for name, expected in original_launchers.items()):
            raise ValueError('Native launcher changed during preparation')
        manifest = {
            'status':'prepared_not_inference_validated',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'native_venv':str(native), 'source_view':str(source),
            'overlay':str(overlay), 'model_view':str(view),
            'pinned_source_files_sha256':dict(SOURCE_HASHES),
            'source_files_sha256':source_files,
            'copied_files_sha256':_tree_hashes(copied),
            'original_launchers_sha256':original_launchers,
            'wrappers_sha256':{name:digest(runtime_stage/'bin'/name) for name in ['python','omlx']},
            'patched_relative_path':PATCH_RELATIVE,
            'patched_source_sha256':digest(copied/PATCH_RELATIVE),
            'source_config_sha256':SOURCE_CONFIG_SHA256,
            'config_sha256':digest(view_stage/'config.json'),
            'mtp_header_sha256':HEAD_HEADER_SHA256,
            'norm_vectors_sha256':dict(NORM_SHA256),
            'norm_convention':{key:'zero_centered_bf16_mtplx' for key in NORM_WIDTHS},
            'linked_files':linked,
        }
        for stage in staging:
            (stage/'norm-overlay-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        for stage, destination in zip(staging, destinations):
            destination.mkdir()  # Exclusive; never replace even an empty directory.
            stat = destination.stat()
            published.append((destination, stat.st_dev, stat.st_ino))
            for entry in sorted(stage.iterdir(), key=lambda p: p.name == 'norm-overlay-manifest.json'):
                entry.rename(destination/entry.name)
        return manifest
    except BaseException:
        for destination, device, inode in reversed(published):
            if destination.exists() and (destination.stat().st_dev, destination.stat().st_ino) == (device, inode):
                shutil.rmtree(destination)
        raise
    finally:
        for stage in staging:
            if stage.exists(): shutil.rmtree(stage)
