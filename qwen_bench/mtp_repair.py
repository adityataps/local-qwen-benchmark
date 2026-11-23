"""Create a separate metadata-only view of the approved mixed-precision MTP head."""
from datetime import datetime, timezone
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile


def read_header(path):
    with Path(path).open('rb') as handle:
        length_bytes=handle.read(8)
        if len(length_bytes)!=8: raise ValueError('Truncated safetensors length')
        length=struct.unpack('<Q',length_bytes)[0]
        if not 0<length<=64*1024*1024: raise ValueError('Unsupported safetensors header size')
        raw=handle.read(length)
        if len(raw)!=length: raise ValueError('Truncated safetensors header')
    header=json.loads(raw)
    payload=Path(path).stat().st_size-8-length
    sizes={'U32':4,'BF16':2,'F16':2,'F32':4,'I64':8,'I32':4,'U64':8,'F64':8,'I16':2,'U16':2,'I8':1,'U8':1,'BOOL':1}
    spans=[]
    for name,tensor in header.items():
        if name=='__metadata__': continue
        shape=tensor.get('shape'); offsets=tensor.get('data_offsets'); width=sizes.get(tensor.get('dtype'))
        if not isinstance(shape,list) or not all(type(n) is int and n>=0 for n in shape) or width is None or not isinstance(offsets,list) or len(offsets)!=2 or not all(type(n) is int for n in offsets):
            raise ValueError('Invalid tensor span metadata: '+name)
        start,end=offsets
        if not 0<=start<=end<=payload or end-start!=math.prod(shape)*width:
            raise ValueError('Tensor span does not match shape/dtype/file length: '+name)
        if end>start: spans.append((start,end))
    cursor=0
    for start,end in sorted(spans):
        if start!=cursor: raise ValueError('Tensor spans overlap or leave a gap')
        cursor=end
    if cursor!=payload: raise ValueError('Unaccounted tensor payload bytes')
    return header,hashlib.sha256(raw).hexdigest()


def publish_view(staging, destination):
    staging=Path(staging); destination=Path(destination)
    destination.mkdir()  # Exclusive reservation; never replace an existing directory.
    inode=destination.stat().st_ino
    try:
        for entry in staging.iterdir():
            if entry.name!='repair-manifest.json': entry.rename(destination/entry.name)
        (staging/'repair-manifest.json').rename(destination/'repair-manifest.json')
    except BaseException:
        if destination.exists() and destination.stat().st_ino==inode: shutil.rmtree(destination)
        raise


def infer_layouts(config, header):
    c=config['text_config']; hidden=c['hidden_size']
    widths={'mlp.gate':hidden,'mlp.shared_expert.down_proj':c['shared_expert_intermediate_size'],
        'mlp.shared_expert.gate_proj':hidden,'mlp.shared_expert.up_proj':hidden,
        'mlp.shared_expert_gate':hidden,'mlp.switch_mlp.down_proj':c['moe_intermediate_size'],
        'mlp.switch_mlp.gate_proj':hidden,'mlp.switch_mlp.up_proj':hidden,
        'self_attn.indexer.index_qk_proj':hidden,'self_attn.k_proj':hidden,
        'self_attn.o_proj':c['num_attention_heads']*c['head_dim'],
        'self_attn.q_proj':hidden,'self_attn.v_proj':hidden}
    result={}
    for key,value in header.items():
        if not key.startswith('mtp.') or not key.endswith('.weight') or value.get('dtype')!='U32': continue
        name=key[:-7]; prefix='mtp.layers.0.'
        suffix=name.removeprefix(prefix)
        if not name.startswith(prefix) or suffix not in widths: raise ValueError('Unsupported packed MTP module: '+name)
        scales=header.get(name+'.scales',{}); biases=header.get(name+'.biases',{})
        weight_shape=value.get('shape',[]); scale_shape=scales.get('shape',[])
        if not weight_shape or not scale_shape or weight_shape[:-1]!=scale_shape[:-1] or biases.get('shape')!=scale_shape or scales.get('dtype') not in ['BF16','F16','F32'] or biases.get('dtype') not in ['BF16','F16','F32']:
            raise ValueError('Inconsistent packed weight/scale/bias shapes: '+name)
        width=widths[suffix]; columns=weight_shape[-1]; groups=scale_shape[-1]
        if width<=0 or columns<=0 or groups<=0 or columns*32%width or width%groups:
            raise ValueError('Non-integral packed layout: '+name)
        bits=columns*32//width; group_size=width//groups
        if bits not in [4,8] or group_size not in [32,64]: raise ValueError('Unsupported packed layout: '+name)
        result[name]={'bits':bits,'group_size':group_size,'mode':'affine'}
    if not result: raise ValueError('No packed MTP modules found')
    return result


def create_view(source, destination, proposal):
    source=Path(source).resolve(); destination=Path(destination).absolute()
    if destination.resolve()==source or source in destination.resolve().parents:
        raise ValueError('Repair destination must be outside the source model')
    if destination.exists() or destination.is_symlink(): raise FileExistsError(destination)
    raw=(source/'config.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=proposal['source_config_sha256']: raise ValueError('Source config changed')
    header,header_hash=read_header(source/'mtp.safetensors')
    if header_hash!=proposal['mtp_header_sha256']: raise ValueError('MTP header changed')
    original=json.loads(raw); layouts=infer_layouts(original,header)
    if layouts!=proposal['inferred_modules']: raise ValueError('Approved inferred layouts differ from actual tensor headers')
    quant=original['quantization']; default={key:quant.get(key,'affine') for key in ['bits','group_size','mode']}
    overrides={name:layout for name,layout in layouts.items() if layout!=default}
    if overrides!=proposal['proposed_overrides']: raise ValueError('Approved overrides differ from actual tensor layouts')
    repaired=copy.deepcopy(original)
    for section in ['quantization','quantization_config']:
        rules=repaired.setdefault(section,copy.deepcopy(quant))
        for name,layout in overrides.items():
            if name in rules and rules[name]!=layout: raise ValueError('Conflicting existing MTP rule: '+name)
            rules[name]=layout
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.mtp-view-',dir=destination.parent))
    try:
        files={}
        for entry in source.iterdir():
            if entry.name in ['config.json','repair-manifest.json'] or entry.name.startswith('.'): continue
            target=entry.resolve()
            (staging/entry.name).symlink_to(target,target_is_directory=entry.is_dir())
            stat=target.stat()
            files[entry.name]={'source':str(target),'size_bytes':stat.st_size,'device':stat.st_dev,'inode':stat.st_ino}
        (staging/'config.json').write_text(json.dumps(repaired,indent=2)+'\n')
        if (source/'config.json').read_bytes()!=raw or read_header(source/'mtp.safetensors')[1]!=header_hash:
            raise ValueError('Source changed while preparing repair')
        manifest={'status':'prepared_not_inference_validated','created_utc':datetime.now(timezone.utc).isoformat(),
            'source':str(source),'destination':str(destination),'source_config_sha256':proposal['source_config_sha256'],
            'mtp_header_sha256':header_hash,'repaired_config_sha256':hashlib.sha256((staging/'config.json').read_bytes()).hexdigest(),
            'inferred_modules':layouts,'overrides':overrides,'linked_files':files}
        (staging/'repair-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        publish_view(staging,destination)
        return manifest
    finally:
        if staging.exists(): shutil.rmtree(staging)


def mtp_activity(log_text):
    pattern=r'MTP\[([^\]]+)\]\s+finish=(\S+)\s+tokens=(\d+)\s+cycles=(\d+).*?accept=(\d+)/(\d+)'
    final={}
    for uid,finish,tokens,cycles,accepted,drafted in re.findall(pattern,log_text):
        final[uid]={'uid':uid,'finish':finish,'tokens':int(tokens),'cycles':int(cycles),'accepted':int(accepted),'drafted':int(drafted)}
    return list(final.values())
