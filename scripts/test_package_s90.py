"""Exercise the complete snapshot builder with isolated synthetic checkouts."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from zipfile import ZipFile


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.module = runpy.run_path(str(Path(__file__).with_name('package-s90.py')))
        self.package = self.module['package']
        self.package.__globals__['SOURCE_COUNT'] = 1
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / 'tree'
        self.out = self.root.parent / 'snapshot.zip'
        (self.root / 'source').mkdir(parents=True)
        self.member = self.root / 'source' / 'demo.txt'
        self.member.write_bytes(b'a\r\nb\nc\r\n')
        (self.root / '.gitattributes').write_text('*.txt text eol=lf\n')
        self.git('init', '-q')
        self.git('add', '.')
        self.git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                 'commit', '-qm', 'fixture')

    def git(self, *args):
        subprocess.run(['git', *args], check=True, cwd=self.root, capture_output=True)

    def test_mixed_line_endings_are_archived_verbatim(self):
        first = self.package(self.root, self.out)
        self.assertEqual(first['crlf_comparisons'], 1)
        self.assertEqual(first, self.package(self.root, self.out, replace=True))
        manifest = json.loads(Path(str(self.out) + '.manifest.json').read_bytes())
        with ZipFile(self.out) as archive:
            value = archive.read('source/demo.txt')
        self.assertEqual(value, self.member.read_bytes())
        self.assertEqual(manifest['files'][-1]['sha256'], hashlib.sha256(value).hexdigest())

    def test_hidden_content_change_rejected_before_replacing_snapshot(self):
        self.package(self.root, self.out)
        old = self.out.read_bytes()
        self.git('update-index', '--assume-unchanged', 'source/demo.txt')
        self.member.write_bytes(b'a\r\nX\nc\r\n')
        with self.assertRaisesRegex(ValueError, 'beyond line endings'):
            self.package(self.root, self.out, replace=True)
        self.assertEqual(old, self.out.read_bytes())

    def test_forbid_non_component_and_binary_normalization(self):
        matches = self.module['_matches_normalized_blob']
        for path, data in [('main.py', b'a\r\n'), ('source/a', b'a\x00\r\n')]:
            clean = data.replace(b'\r\n', b'\n')
            oid = hashlib.sha1(f'blob {len(clean)}\0'.encode() + clean).hexdigest()
            self.assertFalse(matches(path, data, oid))
