"""CPU-only correctness tests. Run with python -m quality.test_training."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from quality import training as t
from quality.packed import Packed
from tokenization.holdout_probe import reachable_answer
from tokenization.run_model_eval import tiny_model


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = json.loads((t.DEFAULT_MODEL_DIR / "zip2zip_config.json").read_text())["compression"]
        cls.tok = t.AutoTokenizer.from_pretrained(t.DEFAULT_MODEL_DIR, local_files_only=True)
        cls.cfg.update(pad_token_id=cls.tok.pad_token_id)
        cls.codec = t.LZWCompressor(**cls.cfg)
        cls.base = cls.cfg["initial_vocab_size"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sample = self.prepare("red cat red cat red cat", "red cat " * 8)
        self.model = tiny_model(t.DEFAULT_MODEL_DIR).bfloat16()
        self.lm = self.model.base_model

    def prepare(self, prompt, answer):
        row = dict(id="example", task="toy", prompt=prompt, answer=answer)
        return t.prepare(row, self.tok, self.codec, self.cfg)

    def args(self, arm, *extra):
        return t.parse_args(["train", "--device", "cpu", "--output", str(self.root),
                             "--arm", arm, "--epochs", "2", "--lr", "0.0005", *extra])

    def test_reference_and_native_prefixes(self):
        s = self.sample
        prompt = s.ids[:s.sites[0] + 1]
        answer = s.ids[len(prompt):]
        _, gold = reachable_answer(prompt, answer, self.cfg, self.codec, False)
        self.assertEqual(gold, s.gold)
        self.assertTrue(all(s.tails))
        self.assertGreater(s.sizes[-1], s.sizes[0])
        modules = t.Combiners(self.model, self.cfg)
        for check in t.prefix_check(self.model, self.cfg, modules, s):
            self.assertLess(check["tv"], 1e-6)
        logits = modules(self.lm, s)[0]
        for i, (n, u) in enumerate(zip(s.sizes, s.gold, strict=True)):
            self.assertTrue(torch.isfinite(logits[i, u]))
            self.assertTrue(torch.isneginf(logits[i, self.base+n:]).all())
        self.assertEqual(s.sites[-1] + 2, len(s.ids))

    @torch.no_grad()
    def test_fp32_all_prefixes(self):
        # Each finite logit must match the independently replayed, causal prefix.
        sample = self.prepare("red cat red cat red cat", "red cat " * 4)
        model = self.model.float()
        modules = t.Combiners(model, self.cfg)
        all_scores = modules(model.base_model, sample)[0]
        for i in range(len(sample.gold)):
            t.set_arm(model, self.cfg, "trim")
            prefix = torch.tensor([sample.units[:sample.start + i + 1]])
            ref = model(input_ids=prefix, attention_mask=torch.ones_like(prefix), use_cache=False)
            torch.testing.assert_close(all_scores[i], ref.logits[0, -1, :all_scores.size(1)],
                                       rtol=0, atol=1e-5)

    def test_empty_codebook(self):
        s = self.prepare("3 4 5", "4")
        self.assertEqual(s.definitions, [])
        modules = t.Combiners(self.model, self.cfg, intra=True)
        logits = modules(self.lm, s)[0]
        teacher = t.teacher_forward(self.lm, s, self.base)
        torch.testing.assert_close(logits, teacher["logits"].float())
        losses = modules.loss(self.lm, s, self.args("B1"))
        self.assertEqual(losses["intra"].item(), 0)
        self.assertTrue(torch.isfinite(losses["loss"]))

    @torch.inference_mode()
    def test_batched_sdpa_decode(self):
        self.lm.config._attn_implementation = "sdpa"
        codec = t.set_arm(self.model, self.cfg, "trim")
        prompts = [[4, 5] * 6, [32007, 32010, 32001], [9, 13, 14, 15, 17, 18, 18]]
        units = [codec.encode(p)[0] for p in prompts]
        pad = self.cfg["pad_token_id"]
        width = max(map(len, units))
        ids = torch.tensor([[pad] * (width - len(u)) + u for u in units])
        mask = (ids != pad).long()
        packed = Packed(self.model, self.cfg, units, 8)
        ref_cache = cache = None
        mgr = self.model.codebook_manager
        for step in range(8):
            logits, cache = packed.step(ids.tolist(), mask, cache, first=step == 0)
            pos = mgr.prepare_input_ids(ids, mask[:, -ids.size(1):])
            torch.testing.assert_close(packed.position_ids, pos)
            out = self.lm(input_ids=ids, attention_mask=mask, position_ids=pos,
                          past_key_values=ref_cache, use_cache=True, logits_to_keep=1)
            ref_cache = out.past_key_values
            torch.testing.assert_close(logits, out.logits[:, -1], atol=0, rtol=0)
            a = [b.to_dict() for b in packed.rust.get_codebooks()]
            b = [b.to_dict() for b in mgr.internal_codebook_manager.get_codebooks()]
            self.assertEqual(a, b)
            # Force a dynamic continuation, a finished row, and a base continuation.
            ids = torch.tensor([[max(a[0])], [pad], [18]])
            mask = torch.cat((mask, torch.tensor([[1], [0], [1]])), dim=1)

    def test_grouped_kl_matches_probability_sum_and_gradient(self):
        x = torch.tensor([[1., 2., 3., 2., -torch.inf, -torch.inf],
                          [-1., 2., 3., 2., 1., 4.]], requires_grad=True)
        first = torch.tensor([0, 0, 2])
        logq = t.grouped_log_probs(x, first)
        p = x.softmax(-1)
        ref = p[:, :3].scatter_add(1, first.expand(2, -1), p[:, 3:])
        torch.testing.assert_close(logq.exp(), ref)
        target = torch.tensor([[0.2, 0.3, 0.5], [0.3, 0.3, 0.4]])
        actual = torch.autograd.grad(F.kl_div(logq, target, reduction="batchmean"), x)[0]
        expected = torch.autograd.grad(F.kl_div(ref.log(), target, reduction="batchmean"), x)[0]
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual[0, -1], 0.)
        self.assertTrue(t.grouped_log_probs(x * 1000., first).isfinite().all())

    def test_teacher_and_losses(self):
        s = self.sample
        teacher = t.teacher_forward(self.lm, s, self.base)
        for arm in ("A1", "A2"):
            args = self.args(arm)
            t.store_teacher(args, s, teacher)
            self.assertTrue(t.cached(args, s, self.base, 32))
            self.assertFalse(t.cached(args, s, self.base, 64))
            other = self.prepare("3 4 5", "4")
            self.assertNotEqual(t.cache_path(args, s), t.cache_path(args, other))
        for arm in t.ARMS:
            with self.subTest(arm=arm):
                args = self.args(arm, *(["--parent", "A3"] if arm == "B2" else []))
                modules = t.Combiners(self.model, self.cfg, intra=arm.startswith("B"), checkpointing=True)
                modules.zero_grad(set_to_none=True)
                values = modules.loss(self.lm, s, args)
                self.assertEqual("kl" in values, arm.startswith("A") or arm == "B2")
                self.assertEqual("hidden" in values, arm in ("A3", "B2"))
                self.assertEqual("intra" in values, arm.startswith("B"))
                expected = (values["ce"] + 0.5 * values.get("kl", 0) + 0.1 * values.get("hidden", 0)
                            + 0.2 * values.get("intra", 0))
                torch.testing.assert_close(values["loss"], expected)
                values["loss"].backward()
                norms = t.gradient_norms(modules, self.model)
                self.assertGreater(norms["input_encoder"], 0)
                self.assertGreater(norms["output_encoder"], 0)
                if modules.aux:
                    for proj in modules.aux:
                        self.assertGreater(proj[1].weight.grad.norm().item(), 0)
                    h = modules(self.lm, s)[1]
                    head = self.lm.get_output_embeddings()
                    ref_losses = [F.cross_entropy(F.linear(h[i], head.weight).float(), torch.tensor(y))
                                  for tail in s.tails for i, y in tail]
                    torch.testing.assert_close(values["intra"], torch.stack(ref_losses).mean())

    def test_save_reload_overfit_and_resume(self):
        # Simulate interruption just after writing the first complete optimizer state.
        args = self.args("B1", "--checkpointing")
        data = [self.sample, self.prepare("cat cat cat", "cat cat cat cat")]
        dest = self.root / "run"
        dest.mkdir()
        atomic = t.write_atomic

        def interrupt(path, fn):
            atomic(path, fn)
            if path.name == "resume.pt":
                raise InterruptedError

        def run(model, root):
            t.run_training(args, self.cfg, data, model, {}, root, {}, "tiny")

        with patch.object(t, "write_atomic", interrupt):
            with self.assertRaises(InterruptedError):
                run(self.model, dest)
        self.assertTrue((dest / "resume.pt").exists())
        run(tiny_model(t.DEFAULT_MODEL_DIR).bfloat16(), dest)
        self.assertFalse((dest / "resume.pt").exists())
        self.assertTrue((dest / "epoch-1/done.json").exists())
        clean = self.root / "uninterrupted"
        clean.mkdir()
        run(tiny_model(t.DEFAULT_MODEL_DIR).bfloat16(), clean)
        saved = t.load_file(dest / "epoch-2" / t.WEIGHTS)
        expected = t.load_file(clean / "epoch-2" / t.WEIGHTS)
        self.assertFalse(any(k.startswith("aux.") for k in saved))
        for k in expected:
            torch.testing.assert_close(saved[k], expected[k], atol=0, rtol=0)
        exported = tiny_model(t.DEFAULT_MODEL_DIR).bfloat16()
        exported.load_pretrained_hyper_encoders(str(dest / "epoch-2"))
        modules = t.Combiners(exported, self.cfg)
        self.assertTrue(t.verify_reload(exported, modules, data[0], dest / "epoch-2" / t.WEIGHTS))
        logs = [json.loads(line) for line in (clean / "train.jsonl").read_text().splitlines()]
        self.assertLess(logs[-1]["loss"], logs[1]["loss"])


if __name__ == "__main__":
    unittest.main()
