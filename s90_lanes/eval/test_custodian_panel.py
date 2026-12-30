"""Contract fixtures only. Never use annotated development splits as unseen panels."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .author import compile_row
from .dataset import read_rows


def fixtures():
    return [compile_row("contract-1", "花架样例 daily 🎈我搬了花架。|支脚稳吗？ 搬:a我,b花架"),
            compile_row("contract-2", "扣子样例 recall 纽扣放窗边了。|记得我捡过。 捡:a我,b0纽扣"),
            compile_row("contract-3", "寒暄样例 qa 晚上好哇。|嗯哼。")]


def bundle(folder, rows=None, **changes):
    from . import custodian
    rows = fixtures() if rows is None else rows
    raw = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows).encode()
    (folder / "rows.jsonl").write_bytes(raw)
    manifest = dict(schema="s90.custodian.panel.v1", purpose="contract_fixture",
                    protocol_sha256=custodian.protocol_digest(), rows_sha256=sha256(raw).hexdigest(),
                    samples=len(rows), families=len({r["family"] for r in rows}),
                    attestations={}, cpu_ms_per_arm=60000, rss_bytes_per_arm=2**32)
    data = json.dumps(dict(manifest, **changes), sort_keys=True).encode()
    (folder / "manifest.json").write_bytes(data)
    return sha256(data).hexdigest()


class PanelTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "panel"
        self.folder.mkdir()

    def test_fixture_byte_pin_and_reviewed_protocol(self):
        from . import custodian
        pin = bundle(self.folder)
        meta, rows = custodian.load_panel(self.folder, pin)
        self.assertEqual(rows, fixtures())
        self.assertEqual(meta["purpose"], "contract_fixture")
        with self.assertRaises(ValueError):
            custodian.load_panel(self.folder, "0"*64)
        with (self.folder / "rows.jsonl").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaises(ValueError):
            custodian.load_panel(self.folder, pin)

    def test_relabelled_train_and_dev_or_duplicate_dialogue_rejected(self):
        from . import custodian
        for split in ("train", "dev"):
            known = read_rows(split)[0]
            for changed in (dict(known, id="renamed", family="renamed"),
                            dict(fixtures()[0], family=known["family"]),
                            dict(fixtures()[0], id=known["id"])):
                with self.subTest(split=split), self.assertRaises(ValueError):
                    custodian.load_panel(self.folder, bundle(self.folder, [changed]))
        rows = fixtures()
        with self.assertRaises(ValueError):
            custodian.load_panel(self.folder, bundle(self.folder, rows+[dict(rows[0], id="copy")]))

    def test_no_labels_or_metadata_inside_worker_turns(self):
        from . import custodian
        for mutate in (lambda row: row["turns"][0].update(gold=[]),
                       lambda row: row["turns"][1].update(id="extra"),
                       lambda row: row.update(id=True),
                       lambda row: row.update(family=" "),
                       lambda row: row["gold"].update(events={}),
                       lambda row: row["gold"]["events"][0].update(predicate=[0, 1, 3])):
            rows = fixtures()
            mutate(rows[0])
            with self.assertRaises(ValueError):
                custodian.load_panel(self.folder, bundle(self.folder, rows))

    def test_incomplete_attestation_limits_and_count_types(self):
        from . import custodian
        for changes in (dict(purpose="custodian"), dict(protocol_sha256="0"*64),
                        dict(samples=True), dict(families=1.0), dict(cpu_ms_per_arm=False),
                        dict(rss_bytes_per_arm=0), dict(arms=["s90-integrated"]), dict(schema="other")):
            with self.subTest(keys=list(changes)), self.assertRaises(ValueError):
                custodian.load_panel(self.folder, bundle(self.folder, fixtures()[:1], **changes))

    def test_duplicate_keys_and_file_aliases_rejected(self):
        from . import custodian
        bundle(self.folder)
        manifest = self.folder / "manifest.json"
        repeated = b'{"families":3,' + manifest.read_bytes()[1:]
        manifest.write_bytes(repeated)
        with self.assertRaises(ValueError):
            custodian.load_panel(self.folder, sha256(repeated).hexdigest())
        pin = bundle(self.folder)
        data = self.folder / "rows.jsonl"
        saved = data.rename(self.folder.parent / "elsewhere")
        data.symlink_to(saved)
        with self.assertRaises(ValueError):
            custodian.load_panel(self.folder, pin)

    def test_unreviewed_gold_aliases_cannot_change_scoring(self):
        from . import custodian
        for alias in (dict(status="unknown"), dict(arguments=[dict(role="cause", span=[0, 0, 2])]),
                      dict(source_text="unbound")):
            rows = fixtures()
            rows[0]["gold"]["events"][0].update(alias)
            with self.subTest(field=list(alias)), self.assertRaises(ValueError):
                custodian.load_panel(self.folder, bundle(self.folder, rows))

    def test_equivalent_family_ids_and_relabelled_frames_cannot_inflate_family_count(self):
        from . import custodian
        for mode in ("alias", "frame"):
            first, second, _ = fixtures()
            if mode == "alias":
                first["family"], second["family"] = "Family", "ＦＡＭＩＬＹ"
            else:
                second = compile_row("different", "别名样例 daily 🎈我搬了桶。|支脚稳吗？ 搬:a我,b桶")
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                custodian.load_panel(self.folder, bundle(self.folder, [first, second]))

    def test_same_family_variants_can_share_a_frame(self):
        from . import custodian
        items = [fixtures()[0], compile_row("variant", "花架样例 daily 🎈我搬了桶。|支脚稳吗？ 搬:a我,b桶")]
        meta, rows = custodian.load_panel(self.folder, bundle(self.folder, items))
        self.assertEqual((meta["families"], rows), (1, items))
