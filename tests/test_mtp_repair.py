import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest


class RepairTest(unittest.TestCase):
    def fixture(self, root):
        source=root/'source'; source.mkdir()
        config={'text_config':{'hidden_size':2560,'moe_intermediate_size':640,'shared_expert_intermediate_size':640,'num_attention_heads':24,'head_dim':256},'quantization':{'bits':4,'group_size':32,'mode':'affine'},'quantization_config':{'bits':4,'group_size':32,'mode':'affine'}}
        (source/'config.json').write_text(json.dumps(config))
        header={}
        for name,weight,scale in [('mtp.layers.0.self_attn.indexer.index_qk_proj',[640,640],[640,40]),('mtp.layers.0.self_attn.k_proj',[512,320],[512,80])]:
            header[name+'.weight']={'dtype':'U32','shape':weight,'data_offsets':[0,4]}
            for suffix in ['scales','biases']: header[name+'.'+suffix]={'dtype':'BF16','shape':scale,'data_offsets':[4,8]}
        offset=0
        for value in header.values():
            size=1
            for dim in value['shape']: size*=dim
            size*=4 if value['dtype']=='U32' else 2
            value['data_offsets']=[offset,offset+size]; offset+=size
        raw=json.dumps(header).encode()
        with (source/'mtp.safetensors').open('wb') as handle:
            handle.write(struct.pack('<Q',len(raw))+raw); handle.truncate(8+len(raw)+offset)
        (source/'tokenizer.json').write_text('{}')
        (source/'repair-manifest.json').write_text('{"existing_source_metadata":true}')
        override={'bits':8,'group_size':64,'mode':'affine'}
        proposal={'source_config_sha256':hashlib.sha256((source/'config.json').read_bytes()).hexdigest(),'mtp_header_sha256':hashlib.sha256(raw).hexdigest(),'inferred_modules':{'mtp.layers.0.self_attn.indexer.index_qk_proj':override,'mtp.layers.0.self_attn.k_proj':{'bits':4,'group_size':32,'mode':'affine'}},'proposed_overrides':{'mtp.layers.0.self_attn.indexer.index_qk_proj':override}}
        return source,proposal

    def test_repair_matches_packed_layout_without_mutating_or_copying_weights(self):
        from qwen_bench import mtp_repair
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,proposal=self.fixture(root)
            before={p.name:p.read_bytes() for p in source.iterdir()}
            manifest=mtp_repair.create_view(source,root/'view',proposal)
            repaired=json.loads((root/'view/config.json').read_text())
            for section in ['quantization','quantization_config']:
                rule=repaired[section]['mtp.layers.0.self_attn.indexer.index_qk_proj']
                self.assertEqual(rule,{'bits':8,'group_size':64,'mode':'affine'})
                self.assertEqual(2560*rule['bits']//32,640)
                self.assertEqual(2560//rule['group_size'],40)
                self.assertNotIn('mtp.layers.0.self_attn.k_proj',repaired[section])
            self.assertTrue((root/'view/mtp.safetensors').samefile(source/'mtp.safetensors'))
            self.assertEqual(before,{p.name:p.read_bytes() for p in source.iterdir()})
            self.assertEqual(manifest['status'],'prepared_not_inference_validated')

    def test_stale_proposal_wrong_layout_and_existing_destination_are_rejected(self):
        from qwen_bench import mtp_repair
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,proposal=self.fixture(root)
            wrong={**proposal,'source_config_sha256':'stale'}
            with self.assertRaises(ValueError): mtp_repair.create_view(source,root/'view',wrong)
            wrong={**proposal,'proposed_overrides':{'mtp.layers.0.self_attn.indexer.index_qk_proj':{'bits':4,'group_size':32,'mode':'affine'}}}
            with self.assertRaises(ValueError): mtp_repair.create_view(source,root/'view',wrong)
            (root/'view').mkdir()
            with self.assertRaises(FileExistsError): mtp_repair.create_view(source,root/'view',proposal)
            with self.assertRaises(ValueError): mtp_repair.create_view(source,source,proposal)

    def test_activity_requires_real_counters_and_retains_last_summary_per_uid(self):
        from qwen_bench import mtp_repair
        log='MTP[7] finish=park tokens=10 cycles=4 tok/cycle=2.5 accept=6/12 (50.0%)\nMTP[7] finish=length tokens=20 cycles=8 tok/cycle=2.5 accept=12/24 (50.0%)\nMTP[8] finish=stop tokens=8 cycles=3 tok/cycle=2.67 accept=5/8 (62.5%)'
        rows=mtp_repair.mtp_activity(log)
        self.assertEqual([(r['uid'],r['accepted'],r['drafted']) for r in rows],[('7',12,24),('8',5,8)])
        self.assertEqual(mtp_repair.mtp_activity('Lightning MTP enabled'),[])

    def test_truncated_header_and_unsupported_packing_fail_before_view_creation(self):
        from qwen_bench import mtp_repair
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,proposal=self.fixture(root)
            path=source/'mtp.safetensors'; original=path.read_bytes()
            path.write_bytes(original[:12])
            with self.assertRaises(ValueError): mtp_repair.create_view(source,root/'view',proposal)
            self.assertFalse((root/'view').exists())
            length=struct.unpack('<Q',original[:8])[0]; header=json.loads(original[8:8+length])
            header['mtp.layers.0.self_attn.indexer.index_qk_proj.weight']['shape']=[640,500]
            raw=json.dumps(header).encode(); path.write_bytes(struct.pack('<Q',len(raw))+raw+original[8+length:])
            proposal['mtp_header_sha256']=hashlib.sha256(raw).hexdigest()
            with self.assertRaises(ValueError): mtp_repair.create_view(source,root/'view',proposal)
            self.assertFalse((root/'view').exists())

    def test_complete_header_with_missing_payload_is_rejected(self):
        from qwen_bench import mtp_repair
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source,proposal=self.fixture(root); path=source/'mtp.safetensors'
            raw=path.read_bytes(); length=struct.unpack('<Q',raw[:8])[0]
            path.write_bytes(raw[:8+length])
            with self.assertRaises(ValueError): mtp_repair.create_view(source,root/'view',proposal)

    def test_publication_does_not_replace_an_existing_empty_directory(self):
        from qwen_bench import mtp_repair
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); staging=root/'staging'; staging.mkdir(); (staging/'repair-manifest.json').write_text('{}')
            dest=root/'dest'; dest.mkdir(); inode=dest.stat().st_ino
            with self.assertRaises(FileExistsError): mtp_repair.publish_view(staging,dest)
            self.assertEqual(dest.stat().st_ino,inode)
            self.assertFalse((dest/'repair-manifest.json').exists())
