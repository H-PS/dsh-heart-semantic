import tempfile,unittest
from pathlib import Path
from pipeline88 import validate, verify, root

class Safety(unittest.TestCase):
    def test_output(self):
        (root/"tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root/'tmp') as folder:
            src=Path(folder)/'src'
            src.write_bytes(b'input')
            with self.assertRaises(FileExistsError): validate(src,src)
            with self.assertRaises(ValueError): validate(src,root/'new')
            with self.assertRaises(ValueError): validate(src,root/'tmp')
            self.assertEqual(validate(src,Path(folder)/'out'),Path(folder)/'out')
    def test_live_rss(self):
        import os, sys
        from bench85 import tree_memory
        if os.name != "nt" and not sys.platform.startswith("linux"):
            self.skipTest("no process sampler on this platform")
        counts = tree_memory(os.getpid())
        self.assertGreaterEqual(counts["processes"], 1)
        self.assertGreater(counts["working_set"], 0)
        self.assertGreaterEqual(counts["sum_process_peak_ws"], counts["working_set"])

    def test_drift(self):
        with self.assertRaises(ValueError): verify({'checks/pipeline88.py':'0'*64})
    def test_pin(self):
        with self.assertRaises(ValueError): verify({})

if __name__=='__main__': unittest.main()
