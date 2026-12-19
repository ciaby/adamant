"""The GGUF -> pack path for the GGUFs llama.cpp's converter writes for Qwen4 (Qwen4-MoE and dense Qwen4 are both arch `qwen4exp`;
a dense one has n_expert 0): the weights it merges are split back, a dense model has no experts section, the source's
next-n block leaves the pack (the engine's MTP reads the checkpoint's mtp.* module, not llama.cpp's next-n tensors),
and --sections-from takes what a pack built from the checkpoint holds.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_gguf.py'
    BASALT_QWEN4_GGUF_DIR=<dir with moe/moe.gguf, nople/nople.gguf, dense/dense.gguf> ...   # also converts the real tiny GGUFs
    (those come from ~/poc/qwen4/mk_gguf.py: tiny transformers checkpoints through llama.cpp's convert_hf_to_gguf.py at 74e7f4465)"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import convert  # noqa: E402
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}
        self.files = []


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, KV)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if "gate.weight" in n and "attn_qkv_gate" in n or "inject" in n and "down_inject" in n])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0), TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})


class FakeFile:
    def __init__(self, metadata):
        self.metadata = dict(metadata)


class NextnTest(unittest.TestCase):
    """Unsloth's and bartowski's Qwen4 GGUFs carry the next-n draft layer as the last block (block_count 41); the pack leaves it
    out and reads as llama.cpp's own 40-block split of the same model."""
    MD = {**KV, "general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1,
          "qwen4exp.attention.recurrent_layers": [True, False, True], "qwen4exp.attention.compress_ratios": [0, 4, 0],
          "qwen4exp.ple.layers": [1], "qwen4exp.ple.head_offsets": [0, 7, 14]}

    def tensors(self, last_has_nextn=True):
        t = [TensorInfo(f"blk.{l}.ffn_gate_exps.weight", [64, 16, 4], 8, "Q8_0", 100 * l) for l in range(3)]
        t += [TensorInfo("blk.2.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 500), TensorInfo("output.weight", [64, 8], 8, "Q8_0", 900)]
        if last_has_nextn:
            t.append(TensorInfo("blk.2.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 700))
        return t

    def model(self, tensors, files=2):
        m = FakeModel(tensors)
        # the first shard holds the model's keys, the others their split keys only
        m.files = [FakeFile(self.MD)] + [FakeFile({"split.no": i}) for i in range(1, files)]
        return m

    def test_the_last_block_leaves_and_the_metadata_reads_without_it(self):
        m = self.model(self.tensors())
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertEqual(set(m.where), {"blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "output.weight"})
        md = m.files[0].metadata
        self.assertEqual(md["qwen4exp.block_count"], 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", md)
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [True, False])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4])
        # lists that are not per layer keep their length, even one as long as the layer count
        self.assertEqual(md["qwen4exp.ple.layers"], [1])
        self.assertEqual(md["qwen4exp.ple.head_offsets"], [0, 7, 14])
        self.assertEqual(m.files[1].metadata, {"split.no": 1})

    def test_the_kept_layers_still_split_their_merged_weights(self):
        t = self.tensors() + [TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000)]
        m = self.model(t)
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertLessEqual({"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"}, set(m.where))

    def test_a_gguf_without_nextn_is_untouched(self):
        md = {k: v for k, v in self.MD.items() if k != "qwen4exp.nextn_predict_layers"}
        m = self.model(self.tensors(last_has_nextn=False))
        m.files[0].metadata = dict(md)
        A.for_architecture("qwen4exp").split_source(m, dict(md))
        self.assertIn("blk.2.ffn_gate_exps.weight", m.where)
        self.assertEqual(m.files[0].metadata, md)

    def test_nextn_marker_in_a_main_block_is_refused_before_mutation(self):
        m = self.model(self.tensors() + [TensorInfo("blk.1.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 800)])
        with self.assertRaisesRegex(S.ConvertError, "blk.1"):
            A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertIn("blk.2.nextn.eh_proj.weight", m.where)

    def test_a_last_block_without_nextn_tensors_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors(last_has_nextn=False)), dict(self.MD))

    def test_no_main_layer_left_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors()), {**self.MD, "qwen4exp.nextn_predict_layers": 3})


@unittest.skipUnless(os.environ.get("BASALT_QWEN4_GGUF_DIR"), "set BASALT_QWEN4_GGUF_DIR to convert llama.cpp's tiny Qwen4 GGUFs")
class TinyGgufTest(unittest.TestCase):
    def convert(self, kind):
        d = Path(os.environ["BASALT_QWEN4_GGUF_DIR"]) / kind / f"{kind}.gguf"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p.basalt"
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--gguf", str(d), "--out",
                                  str(out), "--no-vision"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            index = {line.split()[0] for line in mf.read("dense.index").decode().splitlines() if line and not line.startswith("#")}
            return set(mf.names()), meta, index | set(meta["tensors"])

    def test_moe_with_ple(self):
        names, meta, tensors = self.convert("moe")
        self.assertIn("experts", names)
        self.assertLessEqual({"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
                              "blk.3.hc_attn_down.weight", "blk.3.hc_ffn_inject.weight", "per_layer_token_embd.weight"}, tensors)
        self.assertFalse([n for n in tensors if n.endswith(("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "down_inject.weight"))])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "qwen4")

    def test_without_ple(self):
        names, meta, tensors = self.convert("nople")
        self.assertNotIn("per_layer_token_embd.weight", tensors)
        self.assertFalse([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.")])

    def test_dense_has_no_experts_section(self):
        names, meta, tensors = self.convert("dense")
        self.assertFalse([n for n in names if n.startswith("experts")])
        self.assertLessEqual({"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.3.ffn_down.weight"}, tensors)
        self.assertEqual(meta["gguf_kv"]["general.architecture"], "qwen4exp")
        self.assertEqual(meta["gguf_kv"]["qwen4exp.feed_forward_length"], 384)


class NextnMetaTest(unittest.TestCase):
    """llama.cpp's converter stores the checkpoint's next-n module as the last blocks; the engine's MTP drafter reads
    the checkpoint's mtp.* tensors, so those blocks leave the pack and block_count names the model's layers."""

    def arch(self):
        return A.for_architecture("qwen4exp")

    def test_the_last_blocks_are_the_drafter_s(self):
        kv = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
        self.assertEqual(self.arch().mtp_layers(kv), [40])
        kv = {"qwen4exp.block_count": 6, "qwen4exp.nextn_predict_layers": 2}
        self.assertEqual(self.arch().mtp_layers(kv), [4, 5])

    def test_a_gguf_without_a_next_n_block_has_no_drafter_layers(self):
        self.assertEqual(self.arch().mtp_layers({"qwen4exp.block_count": 40}), [])
        self.assertEqual(self.arch().mtp_layers({"qwen4exp.block_count": 40, "qwen4exp.nextn_predict_layers": 0}), [])
        self.assertEqual(self.arch().mtp_layers({}), [])   # the dense Qwen GGUFs name no qwen4exp keys

    def test_block_count_names_the_pack_s_layers(self):
        kv = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
        ids = self.arch().mtp_layers(kv)
        self.assertEqual(self.arch().pack_kv(kv, ids)["qwen4exp.block_count"], 40)
        self.assertEqual(kv["qwen4exp.block_count"], 41)   # the source's kv is not touched
        self.assertEqual(self.arch().pack_kv(kv, [])["qwen4exp.block_count"], 41)

    def test_only_qwen4exp_drops_its_gguf_next_n(self):
        self.assertFalse(self.arch().mtp_from_gguf)
        self.assertTrue(A.Arch.mtp_from_gguf)              # hy4flash and glm5next pack theirs as mtp/* sections


class NextnDropTest(unittest.TestCase):
    """A Qwen4 GGUF whose converter stored the next-n module as the last block: the pack holds the model's layers only,
    block_count names them, and --verify agrees the drafter's tensors are gone by design."""

    TOKENS = ["a", "b", "c", "d", "e", "f"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.t = t
        rng = np.random.default_rng(0)
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("qwen4exp.block_count", 3, "u32")            # two model layers and the next-n block
        g.add("qwen4exp.nextn_predict_layers", 1, "u32")
        g.add("tokenizer.ggml.tokens", self.TOKENS)
        g.add("tokenizer.chat_template", "{{ x }}")
        router = rng.integers(-8, 9, size=(8, 4)).astype(np.float32)
        attn = rng.standard_normal((3, 8)).astype(np.float32)
        embd = rng.standard_normal((5, 8)).astype(np.float32)
        ple = rng.standard_normal((2, 6)).astype(np.float32)
        hc_down = rng.integers(-8, 9, size=(64, 2)).astype(np.float32) / 4   # GGUF order: ne0 (columns) first
        hc_up = rng.integers(-8, 9, size=(32, 64)).astype(np.float32) / 8
        g.add_f32("token_embd.weight", embd)
        g.add_f32("per_layer_token_embd.weight", ple)
        for l in range(3):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", router)
            g.add_f32(f"blk.{l}.attn_q.weight", attn)
            for role, shape in (("gate", (3, 2, 4)), ("up", (3, 2, 4)), ("down", (2, 3, 4))):
                g.add_f32(f"blk.{l}.ffn_{role}_exps.weight", rng.standard_normal(shape).astype(np.float32))
        g.add_f32("blk.1.hc_attn_down.weight", hc_down)
        g.add_f32("output_hc_up.weight", hc_up)
        g.add_f32("blk.2.nextn.eh_proj.weight", rng.standard_normal((4, 8)).astype(np.float32))
        self.gguf = g.write(t / "m-00001-of-00001.gguf")
        vocab = json.dumps({k: i for i, k in enumerate(self.TOKENS)})
        self.tok = {"tokenizer.json": b"{}", "vocab.json": vocab.encode(), "merges.txt": b"a b\n",
                    "token_type.json": b"[1]", "chat_template.jinja": b"{{ x }}"}
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            for k, v in self.tok.items():
                (d / k).write_bytes(v)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def test_the_next_n_block_leaves_the_pack(self):
        args = type("A", (), dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None,
                                  mtp_dense=None, draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=True,
                                  force=False, sections_from=None))()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            convert.convert(args)
        self.assertIn("next-n draft layer", out.getvalue())
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["gguf_kv"]["qwen4exp.block_count"], 2)
        self.assertFalse([n for n in m.names() if n.startswith("mtp/")])
        index = {line.split()[0] for line in m.read("dense.index").decode().splitlines() if line and not line.startswith("#")}
        self.assertFalse([n for n in index | set(meta["tensors"]) if n.startswith("blk.2.")])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(self.gguf), 4))


class ExpertPromotionTest(unittest.TestCase):
    """A UD-style GGUF whose last expert layer mixes the engine's activation families (a Q6_K gate over Q8_0
    up/down): the converter promotes the gate to Q8_0 so the layer loads, records the promotion, and --verify
    agrees the pack holds the promoted bytes."""

    TOKENS = ["a", "b", "c", "d", "e", "f"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.t = t
        rng = np.random.default_rng(0)
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("qwen4exp.block_count", 2, "u32")
        g.add("tokenizer.ggml.tokens", self.TOKENS)
        g.add("tokenizer.chat_template", "{{ x }}")
        router = rng.integers(-8, 9, size=(8, 4)).astype(np.float32)
        attn = rng.standard_normal((3, 8)).astype(np.float32)
        embd = rng.standard_normal((5, 8)).astype(np.float32)
        ple = rng.standard_normal((2, 6)).astype(np.float32)
        hc_down = rng.integers(-8, 9, size=(64, 2)).astype(np.float32) / 4   # GGUF order: ne0 (columns) first
        hc_up = rng.integers(-8, 9, size=(32, 64)).astype(np.float32) / 8
        g.add_f32("token_embd.weight", embd)
        g.add_f32("per_layer_token_embd.weight", ple)
        for l in range(2):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", router)
            g.add_f32(f"blk.{l}.attn_q.weight", attn)
        # layer 0: one family as stored (Q6_K gate/up, Q8_0 down) -- stays byte for byte
        for role in ("gate", "up"):
            g.add_raw(f"blk.0.ffn_{role}_exps.weight", [16, 16, 4], "Q6_K",
                      S.q6_k(rng.standard_normal((16, 16, 4)).astype(np.float32) / 8))
        g.add_raw("blk.0.ffn_down_exps.weight", [16, 16, 4], "Q8_0",
                  S.q8_0(rng.standard_normal((16, 16, 4)).astype(np.float32) / 8))
        # layer 1: the mix the engine refuses as stored (Q6_K gate, Q8_0 up and down) -- the gate promotes
        g.add_raw("blk.1.ffn_gate_exps.weight", [16, 16, 4], "Q6_K",
                  S.q6_k(rng.standard_normal((16, 16, 4)).astype(np.float32) / 8))
        for role in ("up", "down"):
            g.add_raw(f"blk.1.ffn_{role}_exps.weight", [16, 16, 4], "Q8_0",
                      S.q8_0(rng.standard_normal((16, 16, 4)).astype(np.float32) / 8))
        self.gguf = g.write(t / "m-00001-of-00001.gguf")
        vocab = json.dumps({k: i for i, k in enumerate(self.TOKENS)})
        self.tok = {"tokenizer.json": b"{}", "vocab.json": vocab.encode(), "merges.txt": b"a b\n",
                    "token_type.json": b"[1]", "chat_template.jinja": b"{{ x }}"}
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            for k, v in self.tok.items():
                (d / k).write_bytes(v)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def test_the_mixed_layer_promotes_and_the_pack_verifies(self):
        args = type("A", (), dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None,
                                  mtp_dense=None, draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=True,
                                  force=False, sections_from=None))()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            convert.convert(args)
        self.assertIn("blk.1", out.getvalue())
        m = ModelFile(str(self.t / "out.basalt"))
        meta = json.loads(m.read("meta"))
        recs = meta["conversions"]["experts"]
        self.assertEqual([r["name"] for r in recs], ["blk.1.ffn_gate_exps.weight"])
        self.assertEqual((recs[0]["src_type"], recs[0]["dst_type"]), ("Q6_K", "Q8_0"))
        rows = {int(f[0]): f for f in (line.split() for line in m.read("experts.layout").decode().splitlines())
                if f and not f[0].startswith("#")}
        self.assertEqual(rows[0][1:3], ["14", "8"])       # layer 0 as stored: Q6_K gate/up, Q8_0 down
        self.assertEqual(rows[1][1:3], ["8", "8"])        # layer 1 promoted: Q8_0 gate, Q8_0 down
        # the promoted gate holds ggml's Q8_0 rounding of the stored Q6_K values, per expert, in order
        src = S.SourceModel([self.gguf])
        want = S.q8_0(ggufq.dequantize(src.bytes("blk.1.ffn_gate_exps.weight"), ggufq.GGMLQuantizationType.Q6_K))
        off, blob, per = int(rows[1][3]), int(rows[1][4]), len(want) // 4
        sec = m.read("experts")
        got = b"".join(sec[off + e * blob: off + e * blob + per] for e in range(4))
        self.assertEqual(got, want)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(self.gguf), 4))

    def test_a_type_with_no_dequantizer_is_refused(self):
        rng = np.random.default_rng(1)
        v = rng.standard_normal((16, 16, 4)).astype(np.float32) / 8
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add_raw("blk.0.ffn_gate_exps.weight", [16, 16, 4], "MXFP4", bytes(16 * 16 * 4 // 32 * 17))
        g.add_raw("blk.0.ffn_up_exps.weight", [16, 16, 4], "Q6_K", S.q6_k(v))
        g.add_raw("blk.0.ffn_down_exps.weight", [16, 16, 4], "Q6_K", S.q6_k(v))
        path = g.write(self.t / "mix-00001-of-00001.gguf")
        src = S.SourceModel([path])
        with self.assertRaises(S.ConvertError):
            S.normalize_expert_types(src)


class ExpertGpuUnifyTest(unittest.TestCase):
    """A UD-style GGUF whose layers mix the types the engine's GPU expert kernels cannot run together: a Q4_K gate
    over a Q6_K up unifies to Q6_K, an IQ4_NL gate over a Q8_0 up to Q8_0 (Q6_K would drop bits there), a uniform
    IQ4_NL pair -- a type with no GPU gate/up kernel -- promotes both, and the engine's one mixed pair (IQ2_S over
    IQ2_XXS) stays as stored. The fast kernels' pairing moves the down with the gate/up: a Q4_K down under a
    unified Q6_K gate/up joins Q6_K, and a Q6_K down under a Q8_0 gate/up joins Q8_0. The zero-filled tensors are
    bytes of the right geometry; the converter only dequantizes them."""

    TOKENS = ["a", "b", "c", "d", "e", "f"]
    # per expert (256 values) bytes of the stored types, from the GGUF block geometry
    Q4_K_PER, IQ4_NL_PER, Q6_K_PER, Q8_0_PER, IQ2_S_PER, IQ2_XXS_PER = 144, 144, 210, 272, 82, 66

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.t = t
        rng = np.random.default_rng(0)
        g = GGUFWriter()
        g.add("general.architecture", "qwen4exp")
        g.add("qwen4exp.block_count", 5, "u32")
        g.add("tokenizer.ggml.tokens", self.TOKENS)
        g.add("tokenizer.chat_template", "{{ x }}")
        router = rng.integers(-8, 9, size=(8, 4)).astype(np.float32)
        attn = rng.standard_normal((3, 8)).astype(np.float32)
        embd = rng.standard_normal((5, 8)).astype(np.float32)
        ple = rng.standard_normal((2, 6)).astype(np.float32)
        g.add_f32("token_embd.weight", embd)
        g.add_f32("per_layer_token_embd.weight", ple)
        for l in range(5):
            g.add_f32(f"blk.{l}.ffn_gate_inp.weight", router)
            g.add_f32(f"blk.{l}.attn_q.weight", attn)
        v6 = S.q6_k(rng.standard_normal((16, 16, 4)).astype(np.float32) / 8)
        v8 = S.q8_0(rng.standard_normal((16, 16, 4)).astype(np.float32) / 8)
        # layer 0: the real pack's first shape -- Q4_K gate, Q6_K up, Q4_K down; gate and down unify to Q6_K
        g.add_raw("blk.0.ffn_gate_exps.weight", [16, 16, 4], "Q4_K", bytes(1024 // 256 * self.Q4_K_PER))
        g.add_raw("blk.0.ffn_up_exps.weight", [16, 16, 4], "Q6_K", v6)
        g.add_raw("blk.0.ffn_down_exps.weight", [16, 16, 4], "Q4_K", bytes(1024 // 256 * self.Q4_K_PER))
        # layer 1: IQ4_NL gate over Q8_0 up and down -- the gate promotes to Q8_0, the widest
        g.add_raw("blk.1.ffn_gate_exps.weight", [16, 16, 4], "IQ4_NL", bytes(1024 // 32 * self.IQ4_NL_PER))
        g.add_raw("blk.1.ffn_up_exps.weight", [16, 16, 4], "Q8_0", v8)
        g.add_raw("blk.1.ffn_down_exps.weight", [16, 16, 4], "Q8_0", v8)
        # layer 2: uniform IQ4_NL gate and up -- no GPU gate/up kernel for the type; both promote to Q6_K
        g.add_raw("blk.2.ffn_gate_exps.weight", [16, 16, 4], "IQ4_NL", bytes(1024 // 32 * self.IQ4_NL_PER))
        g.add_raw("blk.2.ffn_up_exps.weight", [16, 16, 4], "IQ4_NL", bytes(1024 // 32 * self.IQ4_NL_PER))
        g.add_raw("blk.2.ffn_down_exps.weight", [16, 16, 4], "Q6_K", v6)
        # layer 3: the engine's one mixed pair -- IQ2_S gate over IQ2_XXS up; stays as stored
        g.add_raw("blk.3.ffn_gate_exps.weight", [16, 16, 4], "IQ2_S", bytes(1024 // 256 * self.IQ2_S_PER))
        g.add_raw("blk.3.ffn_up_exps.weight", [16, 16, 4], "IQ2_XXS", bytes(1024 // 256 * self.IQ2_XXS_PER))
        g.add_raw("blk.3.ffn_down_exps.weight", [16, 16, 4], "Q8_0", v8)
        # layer 4: uniform Q8_0 gate/up over a Q6_K down -- the kernels do not pair a Q8_0 gate/up with a Q6_K
        # down; the down joins Q8_0
        g.add_raw("blk.4.ffn_gate_exps.weight", [16, 16, 4], "Q8_0", bytes(1024 // 32 * self.Q8_0_PER))
        g.add_raw("blk.4.ffn_up_exps.weight", [16, 16, 4], "Q8_0", bytes(1024 // 32 * self.Q8_0_PER))
        g.add_raw("blk.4.ffn_down_exps.weight", [16, 16, 4], "Q6_K", bytes(1024 // 256 * self.Q6_K_PER))
        self.gguf = g.write(t / "m-00001-of-00001.gguf")
        vocab = json.dumps({k: i for i, k in enumerate(self.TOKENS)})
        self.tok = {"tokenizer.json": b"{}", "vocab.json": vocab.encode(), "merges.txt": b"a b\n",
                    "token_type.json": b"[1]", "chat_template.jinja": b"{{ x }}"}
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            for k, v in self.tok.items():
                (d / k).write_bytes(v)
            return sorted(d.iterdir())
        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def test_normalize_promotes_only_what_the_gpu_kernels_cannot_run_together(self):
        src = S.SourceModel([self.gguf])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            recs = S.normalize_expert_types(src)
        self.assertEqual([(r["name"], r["src_type"], r["dst_type"]) for r in recs], [
            ("blk.0.ffn_gate_exps.weight", "Q4_K", "Q6_K"),
            ("blk.0.ffn_down_exps.weight", "Q4_K", "Q6_K"),
            ("blk.1.ffn_gate_exps.weight", "IQ4_NL", "Q8_0"),
            ("blk.2.ffn_gate_exps.weight", "IQ4_NL", "Q6_K"),
            ("blk.2.ffn_up_exps.weight", "IQ4_NL", "Q6_K"),
            ("blk.4.ffn_down_exps.weight", "Q6_K", "Q8_0")])
        self.assertTrue(all(r["exact"] for r in recs))   # the zero-filled fixtures dequantize to zeros
        self.assertIn("blk.0", out.getvalue())
        self.assertIn("blk.2", out.getvalue())
        self.assertIn("blk.4", out.getvalue())
        self.assertNotIn("blk.3", out.getvalue())
        ty = {n: src.where[n][1].type_name for n in src.where if n.endswith("_exps.weight")}
        self.assertEqual(ty["blk.0.ffn_gate_exps.weight"], "Q6_K")
        self.assertEqual(ty["blk.0.ffn_down_exps.weight"], "Q6_K")     # the down follows the gate/up's pairing
        self.assertEqual(ty["blk.3.ffn_gate_exps.weight"], "IQ2_S")    # the engine's mixed pair stays
        self.assertEqual(ty["blk.3.ffn_up_exps.weight"], "IQ2_XXS")
        self.assertEqual(ty["blk.4.ffn_down_exps.weight"], "Q8_0")

    def test_the_pack_carries_the_unified_types_and_verifies(self):
        args = type("A", (), dict(gguf=[str(self.gguf)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None,
                                  mtp_dense=None, draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=True,
                                  force=False, sections_from=None))()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            convert.convert(args)
        self.assertIn("blk.0", out.getvalue())
        m = ModelFile(str(self.t / "out.basalt"))
        rows = {int(f[0]): f for f in (line.split() for line in m.read("experts.layout").decode().splitlines())
                if f and not f[0].startswith("#")}
        self.assertEqual(rows[0][1:3], ["14", "14"])               # gate and down unified to Q6_K
        self.assertEqual(rows[1][1:3], ["8", "8"])
        self.assertEqual(rows[2][1:3], ["14", "14"])
        self.assertEqual([rows[3][1], rows[3][2], rows[3][5]], ["22", "8", "16"])   # the pair, as stored (v7)
        self.assertEqual(rows[4][1:3], ["8", "8"])                 # the down joined the Q8_0 gate/up
        meta = json.loads(m.read("meta"))
        self.assertEqual([r["name"] for r in meta["conversions"]["experts"]], [
            "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.1.ffn_gate_exps.weight",
            "blk.2.ffn_gate_exps.weight", "blk.2.ffn_up_exps.weight", "blk.4.ffn_down_exps.weight"])
        # the promoted tensors hold the requantization of the stored bytes, per expert in order; every other
        # tensor is byte for byte.  Each layer's blob is [gate | up | down] per expert.
        src = S.SourceModel([self.gguf])
        sec = m.read("experts")
        blobs = {0: self.Q6_K_PER * 3, 1: self.Q8_0_PER * 3, 2: self.Q6_K_PER * 3,
                 3: self.IQ2_S_PER + self.IQ2_XXS_PER + self.Q8_0_PER, 4: self.Q8_0_PER * 3}
        offs = {0: (self.Q6_K_PER, self.Q6_K_PER), 1: (self.Q8_0_PER, self.Q8_0_PER),
                2: (self.Q6_K_PER, self.Q6_K_PER), 3: (self.IQ2_S_PER, self.IQ2_XXS_PER),
                4: (self.Q8_0_PER, self.Q8_0_PER)}

        # spelled out per layer, the way the blob reads
        def slices(l, role):
            off, blob = int(rows[l][3]), blobs[l]
            at = {"gate": 0, "up": offs[l][0], "down": offs[l][0] + offs[l][1]}[role]
            per = {"gate": rows[l][1], "up": rows[l][5], "down": rows[l][2]}[role]
            size = {14: self.Q6_K_PER, 12: self.Q4_K_PER, 20: self.IQ4_NL_PER, 8: self.Q8_0_PER,
                    22: self.IQ2_S_PER, 16: self.IQ2_XXS_PER}[int(per)]
            return b"".join(sec[off + e * blob + at: off + e * blob + at + size] for e in range(4))

        def stored(name):
            return src.bytes(name).tobytes()

        self.assertEqual(slices(0, "gate"), S.q6_k(ggufq.dequantize(
            src.bytes("blk.0.ffn_gate_exps.weight"), ggufq.GGMLQuantizationType.Q4_K)))
        self.assertEqual(slices(0, "up"), stored("blk.0.ffn_up_exps.weight"))
        self.assertEqual(slices(0, "down"), S.q6_k(ggufq.dequantize(
            src.bytes("blk.0.ffn_down_exps.weight"), ggufq.GGMLQuantizationType.Q4_K)))
        self.assertEqual(slices(1, "gate"), S.q8_0(ggufq.dequantize(
            src.bytes("blk.1.ffn_gate_exps.weight"), ggufq.GGMLQuantizationType.IQ4_NL)))
        self.assertEqual(slices(1, "up"), stored("blk.1.ffn_up_exps.weight"))
        want2 = S.q6_k(np.zeros(1024, dtype=np.float32))
        self.assertEqual(slices(2, "gate"), want2)
        self.assertEqual(slices(2, "up"), want2)
        self.assertEqual(slices(2, "down"), stored("blk.2.ffn_down_exps.weight"))
        for role in ("gate", "up", "down"):
            self.assertEqual(slices(3, role), stored(f"blk.3.ffn_{role}_exps.weight"))
        want4 = S.q8_0(np.zeros(1024, dtype=np.float32))
        self.assertEqual(slices(4, "gate"), stored("blk.4.ffn_gate_exps.weight"))
        self.assertEqual(slices(4, "up"), stored("blk.4.ffn_up_exps.weight"))
        self.assertEqual(slices(4, "down"), want4)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(self.gguf), 4))


class SameTokensTest(unittest.TestCase):
    """--sections-from: the base pack's token list against the GGUF's."""

    def test_unused_ids_may_be_named_either_way(self):
        pack = ["a", "b", "<|reserved_token_2|>", "<|reserved_token_3|>"]
        gguf = ["a", "b", "[PAD2]", "[PAD3]"]
        self.assertTrue(convert.same_tokens(pack, gguf))
        self.assertTrue(convert.same_tokens(gguf, pack))
        self.assertTrue(convert.same_tokens(pack, list(pack)))
        self.assertFalse(convert.same_tokens(pack, ["a", "b", "[PAD3]", "[PAD2]"]))   # the id must match the name
        self.assertFalse(convert.same_tokens(pack, ["a", "c", "[PAD2]", "[PAD3]"]))
        self.assertFalse(convert.same_tokens(pack, gguf[:3]))
        self.assertFalse(convert.same_tokens(["a", "[PAD1]"], ["a", "x"]))
        self.assertFalse(convert.same_tokens(None, gguf))
        self.assertTrue(convert.same_tokens(None, None))


class MtpLostTest(unittest.TestCase):
    """--sections-from a --one-copy pack: its MTP layer's hyper-connection matrices are only in hc_fp8, which is not copied."""

    def pack(self, path, index_rows, hc_tensors):
        w = ModelWriter(str(path))
        w.add_bytes("mtp/dense", b"\0" * 64)
        w.add_bytes("mtp/dense.index", "".join(f"{n} bf16 1 8 0 16\n" for n in index_rows).encode())
        meta = {"format": 2, "name": "base"}
        if hc_tensors is not None:
            meta["hc_fp8"] = {"tensors": {n: {} for n in hc_tensors}}
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()
        m = ModelFile(str(path))
        return m, json.loads(m.read("meta"))

    def test_matrices_only_hc_fp8_holds_are_lost(self):
        mix = ["mtp.attn_hyper_connection.input_mix_weight_down.weight", "mtp.attn_hyper_connection.input_mix_weight_up.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # --one-copy: the index has the norms only, hc_fp8 the matrices
            m, meta = self.pack(d / "one_copy.basalt", ["attn_hyper_connection.hc_norm.weight"], mix + ["blk.0.hc_attn_down.weight"])
            self.assertEqual(convert.mtp_lost_matrices(m, meta), mix)
            # --hc-fp8 without --one-copy: the layer keeps its own copies, so the MTP drafter still runs
            m, meta = self.pack(d / "hc_fp8.basalt", ["attn_hyper_connection.hc_norm.weight"] + [n[4:] for n in mix], mix)
            self.assertEqual(convert.mtp_lost_matrices(m, meta), [])
            m, meta = self.pack(d / "plain.basalt", ["attn_hyper_connection.hc_norm.weight"], None)   # no hc_fp8 at all
            self.assertEqual(convert.mtp_lost_matrices(m, meta), [])


if __name__ == "__main__":
    unittest.main()
