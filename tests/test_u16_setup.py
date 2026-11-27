"""CPU-only release/resource routing; tiny synthetic dense model headers."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from pi_sensenova import detect, model_setup


class ReleaseSetupTests(unittest.TestCase):
    def resources(self, path):
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"neo_chat"}')
        (path / "tokenizer_config.json").write_text('{}')
        (path / "tokenizer.json").write_text('{}')
        return path

    def weight(self, path):
        data = json.dumps({"fm_head.weight": {"dtype": "BF16"},
                           "language_model.model.layers.0.weight": {"dtype": "BF16"}}).encode()
        path.write_bytes(struct.pack('<Q', len(data)) + data)
        return path

    def test_catalog_keeps_all_official_dense_releases(self):
        for release in ('1', '1.5', '1.6'):
            found = [entry for entry in model_setup.CATALOG.values()
                     if entry.get('version') == release and entry['kind'] == 'folder'
                     and entry['target'] == f'SenseNova-U{release}-8B-MoT']
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]['repo'], f'sensenova/SenseNova-U{release}-8B-MoT')

    def test_moe_has_only_complete_experimental_snapshots(self):
        entries = [item for item in model_setup.CATALOG.values() if 'A3B' in item['repo']]
        self.assertEqual(len(entries), 2)
        self.assertTrue(all(item['kind'] == 'folder' and item['architecture'] == 'qwen3_moe' for item in entries))

    def test_named_release_cannot_conflict_with_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.resources(Path(tmp) / 'SenseNova-U1.6-8B-MoT')
            (folder / 'sensenova-source.json').write_text(json.dumps({
                'repo': 'sensenova/SenseNova-U1.5-8B-MoT'}))
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                detect.release_version(folder)

    def test_renamed_single_file_metadata_preserves_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'renamed.safetensors'
            data = json.dumps({'__metadata__': {'source_repo': 'sensenova/SenseNova-U1.6-8B-MoT'}}).encode()
            path.write_bytes(struct.pack('<Q', len(data)) + data)
            self.assertEqual(detect.release_version(path), '1.6')

    def test_a3b_rejects_same_release_dense_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.weight(root / 'SenseNova-U1-A3B-MoT.safetensors')
            resources = self.resources(root / 'SenseNova-U1-8B-MoT')
            (resources / 'config.json').write_text(json.dumps({
                'model_type': 'neo_chat', 'llm_config': {'model_type': 'qwen3', 'hidden_size': 4096}}))
            with self.assertRaisesRegex(ValueError, 'matching MoE'):
                detect.resolve(model, str(resources))

    def test_u16_never_implicitly_uses_legacy_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.weight(root / 'SenseNova-U1.6-8B-MoT.safetensors')
            self.resources(root / 'SenseNova-resources')
            with self.assertRaisesRegex(ValueError, 'local SenseNova'):
                detect.resolve(model)

    def test_u16_uses_its_sibling_snapshot_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.weight(root / 'SenseNova-U1.6-8B-MoT.safetensors')
            resources = self.resources(root / 'SenseNova-U1.6-8B-MoT')
            self.assertTrue(detect.resolve(model)[1].samefile(resources))

    def test_explicit_cross_release_resources_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.weight(root / 'SenseNova-U1.6-8B-MoT.safetensors')
            resources = self.resources(root / 'SenseNova-U1.5-8B-MoT')
            with self.assertRaisesRegex(ValueError, 'matching resources'):
                detect.resolve(model, str(resources))

    def test_manifest_preserves_release_after_folder_rename(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.resources(Path(tmp) / 'renamed')
            (folder / 'sensenova-source.json').write_text(json.dumps({
                'repo': 'sensenova/SenseNova-U1.6-8B-MoT', 'revision': 'a' * 40}))
            self.assertEqual(detect.model_version(folder), '1.6')

    def test_snapshot_install_records_source_before_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging = root / 'staging'
            staging.mkdir()
            target = root / 'SenseNova-U1.6-8B-MoT'
            def download(**kwargs):
                folder = self.resources(Path(kwargs['local_dir']))
                self.weight(folder / 'model.safetensors')
            model_setup._install_snapshot(download, 'sensenova/SenseNova-U1.6-8B-MoT',
                                          'a' * 40, target, ['*.json'], staging,
                                          model_setup._validate_model)
            self.assertEqual(detect.model_version(target), '1.6')
            self.assertEqual(json.loads((target / 'sensenova-source.json').read_text())['revision'], 'a' * 40)

    def test_incomplete_vocab_is_rejected_at_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.resources(Path(tmp) / 'resources')
            (root / 'tokenizer.json').unlink()
            (root / 'vocab.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'vocabulary'):
                model_setup._validate_resources(root)

    def test_all_six_artifacts_download_only_selected_weight_offline(self):
        entries = [(name, item) for name, item in model_setup.CATALOG.items() if item['kind'] == 'artifact']
        self.assertEqual(len(entries), 6)
        for name, item in entries:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                hub = types.ModuleType('huggingface_hub')
                api = MagicMock()
                api.model_info.return_value.sha = 'f' * 40
                hub.HfApi = MagicMock(return_value=api)
                hub.hf_hub_download = MagicMock()
                def snapshot(**kwargs):
                    self.assertFalse((root / item['target']).exists())
                    self.assertEqual(kwargs['revision'], 'f' * 40)
                    patterns = kwargs['allow_patterns']
                    self.assertIn(item['file'], patterns)
                    self.assertNotIn('*.safetensors', patterns)
                    self.assertNotIn('*.gguf', patterns)
                    folder = self.resources(Path(kwargs['local_dir']))
                    self.weight(folder / item['file'])
                hub.snapshot_download = MagicMock(side_effect=snapshot)
                # Fake weight bytes exercise placement/validation flow, not GGUF
                # parsing. Runtime GGUF architecture tests cover the real reader.
                with patch.dict(sys.modules, {'huggingface_hub': hub}), \
                     patch.object(model_setup, '_models_dir', return_value=root), \
                     patch.object(model_setup, '_refresh'), \
                     patch.object(detect, 'is_ours', return_value=True):
                    statuses = list(model_setup.download(name))
                target = root / item['target']
                weights = [p for p in target.iterdir() if p.suffix in ('.safetensors', '.gguf')]
                self.assertEqual([p.name for p in weights], [item['file']])
                self.assertEqual(detect.release_version(target), '1.6')
                self.assertEqual(json.loads((target / 'sensenova-source.json').read_text())['revision'], 'f' * 40)
                self.assertTrue(statuses[-1].startswith('Ready:'))
                self.assertFalse(any(p.name.startswith('.sensenova-download-') for p in root.iterdir()))
                hub.hf_hub_download.assert_not_called()

    def test_invalid_artifact_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging = root / 'staging'
            staging.mkdir()
            def snapshot(**kwargs):
                folder = self.resources(Path(kwargs['local_dir']))
                (folder / 'bad.gguf').write_bytes(b'bad')
            target = root / 'target'
            with patch.object(detect, 'is_ours', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'signature'):
                    model_setup._install_snapshot(snapshot, 'sensenova/SenseNova-U1.6-8B-MoT-GGUF',
                        'a' * 40, target, [], staging,
                        lambda folder: model_setup._validate_artifact(folder, 'bad.gguf'))
            self.assertFalse(target.exists())

    def test_dense_folder_validator_requires_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            self.weight(root / 'model.safetensors')
            with self.assertRaisesRegex(RuntimeError, 'tokenizer_config'):
                model_setup._validate_model(root)


if __name__ == '__main__':
    unittest.main()
