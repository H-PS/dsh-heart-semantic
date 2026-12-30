"""Ensure optional diagnostics cannot overwrite predictions or existing data."""
from pathlib import Path
import tempfile,subprocess,json,sys,unittest
root=Path(__file__).resolve().parents[1]
class Check(unittest.TestCase):
    def setUp(self):
        (root/'tmp').mkdir(exist_ok=True)
        tmp=tempfile.TemporaryDirectory(dir=root/'tmp')
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.src=self.folder/'source.jsonl'
        self.src.write_text(json.dumps({'turns':[{'speaker':'甲','text':'你好。'}]})+'\n',encoding='utf8')
        self.base=self.folder/'base.jsonl'
        self.base.write_text('{"triples":[]}\n',encoding='utf8')
        self.output=self.folder/'results.jsonl'
    def run_guard(self,command):
        p=subprocess.run([sys.executable,'-B',*command,'--input',self.src,'--output',self.output],
                cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=45)
        self.assertNotEqual(p.returncode,0)
        self.assertFalse(self.output.exists())
    def test_link_alias(self):
        self.run_guard(['link87/rerank.py','--base',self.base,'--stats-json',self.output])
    def test_existing_stats(self):
        s=self.folder/'stats.json'
        s.write_bytes(b'PRESERVE')
        self.run_guard(['link87/rerank.py','--base',self.base,'--stats-json',s])
        self.assertEqual(s.read_bytes(),b'PRESERVE')
    def test_event_alias(self):
        self.run_guard(['event87/predict.py','--sidecar',self.output])
if __name__=='__main__':unittest.main()
