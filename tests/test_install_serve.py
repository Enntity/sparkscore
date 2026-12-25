# SPDX-License-Identifier: Apache-2.0
"""install/serve.py: native Glitter pack and serve command lines from checkpoints.json,
with precision switching and the UMA + NVMe pack store settings."""

import argparse
import os
from unittest.mock import patch
import importlib.util
import shlex
import tempfile
import unittest
from pathlib import Path

# By path, under its own name: demo/serve.py is another `serve` (test_demo_serve.py).
_spec = importlib.util.spec_from_file_location("install_serve", Path(__file__).resolve().parents[1] / "install" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)


def args(**kw):
    base = dict(
        checkpoint="d3-ultra-nvfp4",
        model="/model",
        pack_dir="/packs",
        port=8015,
        precision=None,
        packs=None,
        knowledge_dir=None,
        store_gb=0.0,
        store_disk_gb=0.0,
        store_dir="/store",
    )
    return argparse.Namespace(**{**base, **kw})


def flag(cmd, name):
    return cmd[cmd.index(name) + 1]


class Commands(unittest.TestCase):
    def test_defaults_pack_w4a4_all_fp4_and_serve_natively(self):
        _, pack_cmd, glitter_cmd = serve.commands(args())
        self.assertIsNotNone(pack_cmd)
        self.assertIn("--all-fp4", pack_cmd)
        self.assertEqual(flag(pack_cmd, "--out-dir"), "/packs/d3-ultra-nvfp4-w4a4")
        self.assertEqual(glitter_cmd[:2], ["glitter", "serve-sparkscore"])
        self.assertEqual(flag(glitter_cmd, "--model"), "/packs/d3-ultra-nvfp4-w4a4")
        self.assertEqual(flag(glitter_cmd, "--precision"), "w4a4")
        self.assertEqual(flag(glitter_cmd, "--packs"), "8")
        self.assertNotIn("--store-gb", glitter_cmd)
        self.assertNotIn("--store-dir", glitter_cmd)

    @patch.dict(os.environ, SPARKSCORE_LAYOUT="accuracy")
    def test_nemotron_uses_its_own_packer_and_service(self):
        cfg = args(checkpoint="nemotron-decision-8b-nvfp4")
        _, pack, cmd = serve.commands(cfg)
        self.assertTrue(pack[1].endswith("pack_nemotron.py"))
        self.assertEqual(flag(pack, "--out-dir"), "/packs/nemotron-decision-8b-nvfp4-w4a4")
        self.assertEqual(flag(cmd, "--model"), flag(pack, "--out-dir"))
        self.assertEqual(cmd[:2], ["glitter", "serve-sparkscore"])
        self.assertEqual(flag(cmd, "--model-id"), "sparkscore-nemotron")
        self.assertNotIn("--temperature", cmd)
        self.assertIn("--all-fp4", pack)
        self.assertEqual(flag(cmd, "--host"), "0.0.0.0")
        cfg.precision = "mixed"
        _, pack, cmd = serve.commands(cfg)
        self.assertNotIn("--all-fp4", pack)
        self.assertTrue(flag(cmd, "--model").endswith("-mixed"))
        cfg.precision = "w4a8"
        with self.assertRaises(ValueError):
            serve.commands(cfg)

    @patch.dict(os.environ, SPARKSCORE_LAYOUT="throughput")
    def test_nemotron_shared_state_default_and_override(self):
        cfg = args(checkpoint="nemotron-decision-8b-nvfp4")
        _, pack, cmd = serve.commands(cfg)
        self.assertEqual(flag(cmd, "--layout"), "throughput")
        self.assertNotIn("--all-fp4", pack)
        cfg.precision = "w4a4"
        self.assertIn("--all-fp4", serve.commands(cfg)[1])
        with tempfile.TemporaryDirectory() as d:
            cfg.model = d
            Path(d, "sparkle.json").write_text('{"precision": "mixed"}')
            with self.assertRaisesRegex(ValueError, "prepacked"):
                serve.commands(cfg)
        with self.assertRaises(ValueError):
            serve.commands(args(precision="mixed"))

    def test_nemotron_one_resident_document_or_none(self):
        cfg = args(checkpoint="nemotron-decision-8b-nvfp4", packs=0)
        self.assertEqual(flag(serve.commands(cfg)[2], "--packs"), "0")
        cfg.packs = 1
        self.assertEqual(flag(serve.commands(cfg)[2], "--packs"), "1")
        cfg.packs = 2
        with self.assertRaises(ValueError):
            serve.commands(cfg)

    def test_w4a8_packs_custom_layout_and_passes_precision_flag(self):
        _, pack_cmd, glitter_cmd = serve.commands(args(precision="w4a8"))
        self.assertEqual(flag(pack_cmd, "--layout"), "custom")
        self.assertNotIn("--all-fp4", pack_cmd)
        self.assertEqual(flag(pack_cmd, "--out-dir"), "/packs/d3-ultra-nvfp4-w4a8")
        self.assertEqual(flag(glitter_cmd, "--precision"), "w4a8")

    def test_a_store_sets_its_uma_budget(self):
        _, _, glitter_cmd = serve.commands(args(store_gb=20.0))
        self.assertEqual(flag(glitter_cmd, "--store-gb"), "20")
        self.assertNotIn("--store-dir", glitter_cmd)
        self.assertNotIn("--store-disk-gb", glitter_cmd)

    def test_an_nvme_tier_needs_a_store(self):
        _, _, glitter_cmd = serve.commands(args(store_gb=20.0, store_disk_gb=300.0))
        self.assertEqual(
            (flag(glitter_cmd, "--store-dir"), flag(glitter_cmd, "--store-disk-gb")),
            ("/store", "300"),
        )
        _, _, glitter_cmd = serve.commands(args(store_disk_gb=300.0))
        self.assertNotIn("--store-dir", glitter_cmd)
        self.assertNotIn("--store-disk-gb", glitter_cmd)

    def test_packs_override_replaces_default(self):
        _, _, glitter_cmd = serve.commands(args(packs=24, store_gb=20.0))
        self.assertEqual(flag(glitter_cmd, "--packs"), "24")
        self.assertEqual(glitter_cmd.count("--packs"), 1)
        self.assertIn("glitter serve-sparkscore", shlex.join(glitter_cmd))

    def test_prepacked_glit_directory_skips_pack_step(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "sparkle.json").write_text("{}\n")
            _, pack_cmd, glitter_cmd = serve.commands(args(model=d))
            self.assertIsNone(pack_cmd)
            self.assertEqual(flag(glitter_cmd, "--model"), d)


if __name__ == "__main__":
    unittest.main()
