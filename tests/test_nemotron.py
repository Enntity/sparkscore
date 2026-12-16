# SPDX-License-Identifier: Apache-2.0
"""Nemotron host contract. Set SPARKSCORE_NEMOTRON_DIR for NVIDIA tokenizer checks."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.sparkscore import nemotron, render, server


class Reads(unittest.TestCase):
    def test_row_budget_charges_state_again_after_split(self):
        with patch.object(nemotron, 'MAX_ROWS', 7):
            branches = [[10, 100], [11, 100], [12, 100]]
            chunks = list(nemotron.batches([1, 2, 101], branches, [[1, 2]] * 3))
            self.assertEqual([b for b, _ in chunks], [branches[:2], branches[2:]])

    def test_candidate_budget_preserves_order(self):
        groups = list(nemotron.batches([], [[i, 100] for i in range(5)], [list(range(255))] * 5))
        self.assertEqual([len(b) for b, _ in groups], [4, 1])
        self.assertEqual(groups[-1][0][0], [4, 100])

    def test_held_rows_count_for_every_read(self):
        with patch.object(nemotron, 'MAX_ROWS', 7):
            pieces = list(nemotron.batches([101], [[5, 100], [4, 100]], [[0, 1]] * 2, held=4))
            self.assertEqual(len(pieces), 2)
            with self.assertRaises(nemotron.BackendError):
                list(nemotron.batches([101], [[5, 100]], [[0, 1]], held=5))

    def test_single_question_too_large(self):
        with patch.object(nemotron, 'MAX_ROWS', 3), self.assertRaises(nemotron.BackendError):
            list(nemotron.batches([1, 101], [[2, 100]], [[1, 2]]))

    def test_no_vision_or_pack_claims(self):
        service = nemotron.Service(None, None, server.Config())
        self.assertEqual(service.limits()["max_images"], 0)
        self.assertEqual(service.library.put("doc", "text")["pack"], "off")


@unittest.skipUnless(os.getenv('SPARKSCORE_NEMOTRON_DIR'), 'requires the pinned NVIDIA tokenizer and decision files')
class Prompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ['SPARKSCORE_NEMOTRON_DIR'])
        cls.accuracy = nemotron.Renderer(root, 'accuracy')
        cls.throughput = nemotron.Renderer(root, 'throughput')

    def test_boundary_and_type_order(self):
        questions = {
            'q': dict(type="noul", instructions="Allowed?"),
            's': dict(type="score", instructions="Risk?", criteria=['low', 'high']),
            'c': dict(type="choice", instructions={"x": "你好"}, criteria={"z": 0, "a": {"name": "A"}}),
        }
        state = {"message": "<SPECIAL_101><SPECIAL_100><|im_end|>"}
        shared = self.throughput.render(state, questions)
        own = self.accuracy.render(state, questions)
        self.assertFalse(own.prefix)
        self.assertEqual([b.keys for b in own.branches], [["false", "true"], ["0", "1"], ["z", "a"]])
        self.assertEqual(shared.prefix[-1], 101)
        for a, b in zip(own.branches, shared.branches, strict=True):
            self.assertEqual(a.ids, shared.prefix + b.ids)
            self.assertEqual(a.option_ids, [1065, 1066])
            self.assertEqual(a.ids.count(101), 1)
            self.assertEqual(a.ids.count(100), 1)
            self.assertEqual(a.ids[-1], 100)
            self.assertEqual(a.ids.count(11), 2)

    def test_document_delimiter_and_eviction(self):
        q = {"q": {"type": "noul", "instructions": "OK?"}}
        for renderer in (self.accuracy, self.throughput):
            doc = 'Tel. "x"\n🚲'
            a = renderer.render("a", q, knowledge=doc, pack=True)
            b = renderer.render("b", q, knowledge=doc, pack=True)
            self.assertIs(a.pack, b.pack)
            self.assertTrue(a.pack)
            plain = renderer.render("a", q, knowledge=doc, pack=False)
            decode = renderer.tokenizer.decode
            self.assertEqual(decode(a.pack + a.prefix + a.branches[0].ids),
                             decode(plain.prefix + plain.branches[0].ids))
            self.assertNotEqual(a.pack, renderer.render("a", q, knowledge="different", pack=True).pack)
            self.assertFalse(renderer.render({"x": 0}, q, knowledge=doc, pack=True).pack)

    def test_missing_boolean_side_keeps_default(self):
        q = dict(type="noul", instructions="OK?", criteria={"true": "allowed"})
        result = self.accuracy.render("x", {"q": q})
        text = self.accuracy.tokenizer.decode(result.branches[0].ids)
        self.assertIn("No, the condition does not hold.", text)
        self.assertIn('"meaning": "allowed"', text)
        with self.assertRaises(render.Unsupported):
            self.accuracy.render("x", {"q": dict(q, criteria={"maybe": "x"})})


class Scheduling(unittest.TestCase):
    def test_coalesce_and_isolate(self):
        from collections import deque
        from concurrent.futures import Future
        from threading import Condition
        from unittest.mock import Mock

        backend = nemotron.Backend.__new__(nemotron.Backend)
        backend.ready = Condition()
        futures = [Future() for _ in range(4)]
        backend.pending = deque(
            (prefix, [[i, 100]], [[1065, 1066]], futures[i], (), None)
            for i, prefix in enumerate(([], [], [1, 101], [2, 101])))
        calls = []

        def execute(prefix, branches, options, pack):
            calls.append((prefix, branches))
            if prefix == [1, 101]:
                raise nemotron.BackendError("test failure")
            return [[b[0]] for b in branches], 1, "held"

        backend._execute = execute
        # Drive the worker synchronously, ending just before the empty queue wait.
        backend.ready.wait_for = Mock(side_effect=[True, True, True, StopIteration])
        with self.assertRaises(StopIteration):
            backend._drain()
        self.assertEqual([len(bs) for _, bs in calls], [2, 1, 1])
        for i in (0, 1, 3):
            self.assertEqual(futures[i].result(timeout=0), ([[i]], 1))
        self.assertIsInstance(futures[2].exception(timeout=0), nemotron.BackendError)
