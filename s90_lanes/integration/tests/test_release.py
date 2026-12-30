from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from s90_lanes.integration.scripts import package_release as release
from s90_lanes.integration.scripts import rollback


class LocalRepository(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "repo"
        self.root.mkdir()
        self.out = self.root.parent / "dist"
        self.git("init", "-q", "-b", "test")
        self.payload = self.root / "s90_lanes" / "integration" / "example.py"
        self.payload.parent.mkdir(parents=True)
        self.payload.write_text("value = '中文'\n", encoding="utf-8")
        self.commit()

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture",
                                        "-c", "user.email=test@example.invalid", *args],
                                       cwd=self.root, text=True).strip()

    def commit(self):
        self.git("add", "-f", "--", "s90_lanes")
        self.git("commit", "-qm", "test fixture")

    def test_package_hashes_and_reproducibility(self):
        for name in ("__pycache__/stale.py", ".env", "data/examples.jsonl", ".hidden.py"):
            path = self.payload.parent / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("omitted", encoding="utf-8")
        self.commit()
        self.git("tag", "verified")
        plan = release.package(self.root, self.out, dry_run=True)
        self.assertFalse(self.out.exists())
        name = self.payload.relative_to(self.root).as_posix()
        self.assertEqual(plan["paths"], [name])
        report = release.package(self.root, self.out)
        self.assertEqual(report["file_count"], 1)
        self.assertEqual(report["commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(report["tags"], ["verified"])
        self.assertEqual(report["size_bytes"], self.payload.stat().st_size)
        self.assertEqual((self.out / release.BUNDLE).stat().st_size, report["archive"]["size_bytes"])
        manifest = (self.out / release.MANIFEST).read_bytes()
        metadata = json.loads(manifest)
        self.assertEqual(metadata["archive"], report["archive"])
        digest = sha256(self.payload.read_bytes()).hexdigest()
        self.assertEqual(metadata["files"][0]["sha256"], digest)
        # Independently hash a synthetic archive written entirely in memory.
        stream = BytesIO()
        release._archive(self.root, [name], stream)
        outer = sha256(stream.getvalue()).hexdigest()
        self.assertEqual(report["archive"]["sha256"], outer)
        self.assertEqual((self.out / release.SUMS).read_text(encoding="utf-8").splitlines(),
                         [f"{digest}  {name}", f"{outer}  {release.BUNDLE}",
                          f"{sha256(manifest).hexdigest()}  {release.MANIFEST}"])
        self.payload.touch()
        self.assertEqual(report, release.package(self.root, self.root.parent / "again"))
        with self.assertRaises(ValueError):
            release.package(self.root, self.out)

    def test_reject_dirty_content_and_symlinks(self):
        self.payload.write_text("different", encoding="utf-8")
        with self.assertRaises(ValueError):
            release.package(self.root, self.out)
        self.payload.unlink()
        self.payload.symlink_to(self.root.parent / "elsewhere")
        self.commit()
        with self.assertRaises(ValueError):
            release.package(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_staged_deletion_even_when_other_payloads_remain(self):
        sibling = self.payload.with_name("another.py")
        sibling.write_text("value = 2\n", encoding="utf-8")
        self.commit()
        self.git("rm", "-q", "--", str(sibling))
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run), self.assertRaises(ValueError):
                release.package(self.root, self.out, dry_run=dry_run)
        self.assertFalse(self.out.exists())

    def test_dry_run_cli_does_not_write_or_move_head(self):
        before = self.git("rev-parse", "HEAD")
        command = [sys.executable, "-B", release.__file__, "--root", self.root,
                   "--out", self.out, "--dry-run"]
        plan = json.loads(subprocess.check_output(command, text=True))
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["commit"], before)
        self.assertEqual(plan["paths"], [self.payload.relative_to(self.root).as_posix()])
        self.assertFalse(self.out.exists())
        self.assertEqual(self.git("rev-parse", "HEAD"), before)

    def test_checkpoint_and_rollback(self):
        old = rollback.run(self.root, "checkpoint", "before")
        self.assertEqual(rollback.run(self.root, "list-tags")["tags"], ["before"])
        self.payload.write_text("value = 2\n", encoding="utf-8")
        self.commit()
        head = self.git("rev-parse", "HEAD")
        command = [sys.executable, "-B", rollback.__file__, "--root", self.root, "rollback", "before"]
        plan = json.loads(subprocess.check_output(command, text=True))
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["target"], old["commit"])
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertEqual(self.git("branch", "--show-current"), "test")
        actual = json.loads(subprocess.check_output([*command, "--execute"], text=True))
        self.assertFalse(actual["dry_run"])
        self.assertEqual(self.git("rev-parse", "HEAD"), old["commit"])
        self.assertEqual(self.git("branch", "--show-current"), "")
        self.assertEqual(self.git("rev-parse", "refs/heads/test"), head)
        self.git(*actual["restore"][1:])
        self.assertEqual(self.git("rev-parse", "HEAD"), head)

    def test_ignored_file_collision(self):
        rollback.run(self.root, "checkpoint", "before")
        self.payload.unlink()
        (self.payload.parent / ".gitignore").write_text("example.py\n", encoding="utf-8")
        self.commit()
        self.payload.write_text("local", encoding="utf-8")
        self.assertEqual(self.git("status", "--porcelain"), "")
        with self.assertRaises(ValueError):
            rollback.run(self.root, "rollback", "before", execute=True)
        self.assertEqual(self.payload.read_text(encoding="utf-8"), "local")

    def test_rollback_guardrails(self):
        checkpoint = rollback.run(self.root, "checkpoint")
        self.assertTrue(checkpoint["tag"].startswith("s90-checkpoint-"))
        for unsafe in ("--help", "test", "HEAD~1", "../bad", "unknown", "test^{commit}"):
            with self.assertRaises(ValueError):
                rollback.run(self.root, "rollback", unsafe, execute=True)
        with self.assertRaises(ValueError):
            rollback.run(self.root, "checkpoint", checkpoint["tag"])
        self.payload.write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            rollback.run(self.root, "rollback", checkpoint["tag"], execute=True)
        with self.assertRaises(ValueError):
            rollback.run(self.root, "checkpoint")
        self.assertEqual(self.payload.read_text(encoding="utf-8"), "changed")
