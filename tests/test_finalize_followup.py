import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class FinalizeFollowupTest(unittest.TestCase):
    def module(self):
        path=Path(__file__).resolve().parents[1]/'scripts/finalize_followup.py'
        self.assertTrue(path.exists(),'completion controller missing')
        spec=importlib.util.spec_from_file_location('finalize',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_incomplete_pipeline_is_rejected_before_postprocessing(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'pipeline-status.json').write_text(json.dumps({'status':'running'}))
            with self.assertRaises(RuntimeError):m.require_pipeline(root)
            self.assertEqual({p.name for p in root.iterdir()},{'pipeline-status.json'})

    def test_vault_export_preserves_draft_and_is_idempotent(self):
        m=self.module()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);vault=root/'vault';post=vault/'Personal/Blog'/m.POST
            post.mkdir(parents=True);snapshot=root/'snapshot';snapshot.mkdir();backup=root/'backup'
            (snapshot/'README.md').write_text('# Final evidence\n\nNumeric comparison.\n')
            draft=post/(m.POST+'.md');original="---\ncreated: '2026-11-21'\nmodified: '2026-11-21'\nstatus: research-draft\n---\n\nUser draft stays.\n"
            draft.write_text(original)
            (post/'Qwen benchmark - Experiment results.md').write_text('# Results\n\nOld observations stay.\n')
            (post/'Qwen benchmark - Remaining tests.md').write_text('# Remaining\n\n- [ ] Required trial\n\n## Optional deployment checks\n\n- [ ] Higher concurrency\n')
            m.update_vault(vault,snapshot,backup,True)
            m.update_vault(vault,snapshot,backup,True)
            self.assertIn('User draft stays.',draft.read_text())
            self.assertIn('status: research-draft',draft.read_text())
            self.assertIn("created: '2026-11-21'",draft.read_text())
            self.assertEqual((post/(m.FINAL+'.md')).read_text().count('Numeric comparison.'),1)
            self.assertEqual((backup/draft.name).read_text(),original)
            plan=(post/'Qwen benchmark - Remaining tests.md').read_text()
            self.assertIn('- [x] Required trial',plan);self.assertIn('- [ ] Higher concurrency',plan)


if __name__=='__main__':unittest.main()
