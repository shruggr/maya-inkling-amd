"""serve/test_ik2_amd.py - Inkling-2-Small on maya-ik2's AMD build (its HIP build, src/ik2/hip) under the family "ik2",
beside Inkling-2-Mini's CUDA build, and what the server does for the model beyond serve/test_inkling2_frontend.py: a
config of either build is the family "ik2", the engine line each one gets, the AMD build's Models page settings, a
tokenizer folder with the GGUF's template swapped for thinkingmachines' own, a tool result headed by its tool's name,
another role's message a stop, the loop guard's view of a call and the prompts it continues with, a tool result's
picture as a note, and pictures: the Models page's Images switch with the setup's encoder, the free VRAM of an AMD
card as its driver says, and the encoder started in the room the engine lends it - or on the CPU when it does not.

    python -m unittest serve.test_ik2_amd

Offline, no GPU: the template, tokenizer and scripted engine of serve/test_inkling2_frontend.py.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from serve import loop_guard, models, server
from serve.frontend import inkling_messages, openai_to_messages
from serve.test_inkling2_frontend import (ASK, CALL, END, EOS, MODEL, PUBLIC, TEXT, TOOL, TOOLS, USER, public,
                                          service)

AMD = {"exe": "/home/me/project-maya/build-hip/maya-ik2",
       "args": ["--pack", "/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/maya-ik2", "--max-context", "32768"],
       "tokenizer": "/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/maya-ik2/tokenizer",
       "model_name": "inkling-2-small", "gpu": [0, 1, 2, 3], "backend": "hip",
       "installer": {"family": "ik2", "ik2_quant": "ud-q2_k_xl", "quant": "unsloth UD-Q2_K_XL"}}
CUDA = {"exe": "/opt/maya/build/maya-ik2", "gpu": [0, 1], "model_name": "inkling-2-small",
        "args": ["--model", "/models/Inkling-2-Small-UD-Q3_K_XL-00001-of-00005.gguf", "--max-context", "32768",
                 "--gpus", "2"]}
ROUND = ASK + [
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": [
        {"type": "text", "text": "a map:"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB"}}]}]


class Family(unittest.TestCase):
    def test_one_family_two_engines(self):
        Q = server.maya_quants
        self.assertEqual(Q.family_of(AMD), "ik2")       # (by its engine's name: its --pack is not DeepSeek's)
        self.assertEqual(Q.family_of(CUDA), "ik2")
        self.assertEqual(Q.family_of(dict(AMD, exe="/x/engine")), "ik2")   # (by its record: its --pack is not DeepSeek's)
        self.assertEqual(Q.model_defaults(AMD), Q.model_defaults(CUDA))   # (Inkling-2-Small's, on either build)
        self.assertEqual(Q.model_key(AMD), "ik2")
        self.assertFalse(Q.is_ik2_mini(AMD))                               # (the AMD setup's record: not Mini's)
        self.assertTrue(Q.is_ik2_mini({"installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT}}))
        self.assertEqual(Q.config_key(AMD), "ud-q2_k_xl")
        self.assertEqual(Q.shown("ik2", "ud-q2_k_xl"), "Inkling 2 Small · unsloth UD-Q2_K_XL")
        self.assertEqual(Q.shown("ik2", Q.IK2_QUANT), "Inkling 2 Mini · unsloth UD-Q4_K_XL")
        self.assertEqual(Q.config_stem("ik2", "ud-q2_k_xl"), "maya-inkling-2-small")
        self.assertEqual(Q.resolve("inkling-2-small"), ("ik2", "ud-q2_k_xl"))
        self.assertEqual(Q.resolve("inkling-2-mini"), ("ik2", Q.IK2_QUANT))

    def test_engine_line(self):
        # (several GPUs: maya-ik2 takes the server's layer split; maya-ik2 stops at the flag - its own --gpus)
        self.assertEqual(server.engine_args(AMD), AMD["args"] + ["--layer-split", "auto"])
        self.assertEqual(server.engine_args(CUDA), CUDA["args"])
        self.assertEqual(server.child_env(AMD)["HIP_VISIBLE_DEVICES"], "0,1,2,3")

    def test_models_page(self):
        cfg = AMD
        self.assertTrue(models.ik2_amd(cfg))
        self.assertFalse(models.ik2_amd(CUDA))
        self.assertEqual(models.family(cfg), "ik2")
        s = models.settings_of(cfg)
        self.assertEqual((s["context"], s["gpus"], s["images"]), (32768, cfg["gpu"], False))
        self.assertEqual(models.choices(cfg)["images"], False)
        out = models.apply(cfg, {"context": 65536, "gpus": [0, 1]})
        self.assertEqual(out["args"], [a if a != "32768" else "65536" for a in cfg["args"]])
        self.assertEqual(out["gpu"], [0, 1])
        with self.assertRaises(ValueError):
            models.apply(cfg, {"expert_cache": 100})                     # (GLM's: not this engine's)
        with self.assertRaises(ValueError):
            models.apply(cfg, {"images": True})
        with self.assertRaises(ValueError):
            models.apply(cfg, {"kv": "fp8"})                             # (Inkling-2-Mini's: not the AMD build's)

    def test_models_page_pictures(self):
        """With the setup's encoder ("vision"): Images on, the switch keeps the entry as "vision_off" and back, and a
        setting that does not name Images leaves it as it is."""
        vision = {"exe": "/m/build-vision/bin/maya-vision", "mmproj": "/models/Inkling-2-Small-GGUF/mmproj-F16.gguf",
                  "gpu": True}
        cfg = dict(AMD, vision=vision)
        self.assertTrue(models.settings_of(cfg)["images"])
        self.assertTrue(models.choices(cfg)["images"])
        self.assertNotIn("text_only", models.choices(cfg))
        self.assertTrue(models.choices(AMD)["text_only"])                  # (no encoder set up: text only, said so)
        off = models.apply(cfg, {"images": False})
        self.assertEqual((off.get("vision"), off["vision_off"]), (None, vision))
        self.assertFalse(models.settings_of(off)["images"])
        self.assertTrue(models.choices(off)["images"])                     # (it can be switched on again)
        self.assertEqual(models.apply(off, {"images": True})["vision"], vision)
        self.assertEqual(models.apply(cfg, {"context": 65536})["vision"], vision)

    def test_amd_free_vram(self):
        """The free VRAM of a card by HIP's number: KFD's GPU nodes in order (the CPU's skipped) to its render node,
        total - used there; None for a card that is not there."""
        with tempfile.TemporaryDirectory() as t:
            nodes = os.path.join(t, "class", "kfd", "kfd", "topology", "nodes")
            for n, props in (("0", "simd_count 0\ngfx_target_version 0\n"),
                             ("1", "simd_count 128\ngfx_target_version 120001\ndrm_render_minor 128\n"),
                             ("2", "simd_count 128\ngfx_target_version 120001\ndrm_render_minor 129\n")):
                os.makedirs(os.path.join(nodes, n))
                Path(nodes, n, "properties").write_text(props, encoding="utf-8")
            for minor, used in ((128, 30 << 30), (129, 1 << 30)):
                dev = Path(t, "class", "drm", f"renderD{minor}", "device")
                dev.mkdir(parents=True)
                (dev / "mem_info_vram_total").write_text(str(32 << 30), encoding="utf-8")
                (dev / "mem_info_vram_used").write_text(str(used), encoding="utf-8")
                (dev / "mem_info_gtt_total").write_text(str(64 << 30), encoding="utf-8")
            self.assertEqual(server.amd_gpu_free_bytes(0, t), 2 << 30)
            self.assertEqual(server.amd_gpu_free_bytes(1, t), 31 << 30)
            self.assertIsNone(server.amd_gpu_free_bytes(2, t))

    def test_encoder_in_lent_room_or_on_the_cpu(self):
        """On demand with lending (maya-ik2's AMD build): VLEND granted - the encoder on the GPU, VRECLAIM once it ends;
        VLEND refused (ERR: ValueError) - this request's pictures on the CPU (--gpu dropped, no GPU visible to HIP or
        CUDA), nothing to take back."""
        with tempfile.TemporaryDirectory() as t:
            rec = Path(t) / "rec.jsonl"
            exe = Path(t) / "fake-vision"
            exe.write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                           f"open({str(rec)!r}, 'a').write(json.dumps({{'args': sys.argv[1:], "
                           "'hip': os.environ.get('HIP_VISIBLE_DEVICES'), 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')})"
                           " + '\\n')\nprint('READY', flush=True)\nfor line in sys.stdin:\n    if line.strip() == 'QUIT':\n"
                           "        break\n", encoding="utf-8")
            exe.chmod(0o755)
            calls = []
            v = server.Vision({"exe": str(exe), "mmproj": "/m/mmproj-F16.gguf", "gpu": True},
                              env=dict(os.environ, HIP_VISIBLE_DEVICES="0"), start=False)
            v.lend, v.reclaim = (lambda: calls.append("lend")), (lambda: calls.append("reclaim"))
            v.cpu_fallback, v.cpu_threads = True, 24
            with v.active():
                v._start()
                self.assertTrue(v.on_gpu)
            self.assertEqual(calls, ["lend", "reclaim"])

            def refuse():
                calls.append("lend refused")
                raise ValueError("GPU 0: 1761 MiB to lend, the moves did not finish")
            v.lend = refuse
            with v.active():
                v._start()
                self.assertFalse(v.on_gpu)
            self.assertEqual(calls, ["lend", "reclaim", "lend refused"])
            runs = [json.loads(x) for x in rec.read_text(encoding="utf-8").splitlines()]
            self.assertIn("--gpu", runs[0]["args"])
            self.assertEqual(runs[0]["hip"], "0")
            self.assertNotIn("--gpu", runs[1]["args"])
            self.assertEqual((runs[1]["hip"], runs[1]["cuda"]), ("", ""))
            self.assertEqual(runs[1]["args"][runs[1]["args"].index("--threads") + 1], "24")
            v.cpu_fallback = False                                          # (no fallback: the error goes up)
            with self.assertRaises(ValueError):
                v._start()

    def test_setup_side(self):
        import maya
        self.assertEqual(maya.config_family(AMD), "ik2")
        self.assertEqual(maya.setup_title(AMD), "Inkling-2-Small")
        self.assertEqual(maya.setup_title(dict(CUDA, model_name="inkling-2-mini")), "Inkling-2-Mini")
        maya.select_build_backend("hip")
        self.assertEqual(maya.exe_for_target("maya-ik2").name, "maya-ik2")
        self.assertEqual(maya.bench_exe(AMD), maya.exe_for_target("maya-ik2"))
        maya.select_build_backend("cuda")


class Template(unittest.TestCase):
    def test_the_ggufs_template_is_swapped_for_the_official_one(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "chat_template.jinja").write_text(
                "{# llama.cpp's conversion #}<|message_model|>{{ x }}<|content_invoke_tool_json|>", encoding="utf-8")
            self.assertEqual(server.chat_template_path(d), PUBLIC)
            (Path(d) / "chat_template.jinja").write_text(PUBLIC.read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(server.chat_template_path(d), Path(d) / "chat_template.jinja")

    def test_tool_results_named_by_their_call(self):
        calls = [{"type": "function", "function": {"name": n, "arguments": {}}} for n in ("get_weather", "get_time")]
        msgs = ASK + [{"role": "assistant", "content": "", "tool_calls": calls},
                      {"role": "tool", "content": "sunny"}, {"role": "tool", "content": "noon"},
                      {"role": "tool", "content": "one more than the calls"}]
        self.assertEqual([m.get("name") for m in inkling_messages(msgs)[2:]], ["get_weather", "get_time", None])
        text = public().render(msgs, tools=TOOLS)
        self.assertIn(TOOL + "get_weather" + TEXT + "sunny" + END + TOOL + "get_time" + TEXT + "noon" + END, text)
        # (as the server's own conversion leaves a client's messages: no ids, no names)
        got, tools, kw = openai_to_messages({"messages": ROUND[:2] + [dict(ROUND[2], content="18 C")], "tools": TOOLS})
        self.assertIn(TOOL + "get_weather" + TEXT + "18 C" + END, public().render(got, tools=tools))


class Serving(unittest.TestCase):
    def test_another_roles_message_is_a_stop(self):
        svc, _, tok = service("x")
        ids = tok.special_tokens
        self.assertLessEqual({ids[EOS], ids["<|endoftext|>"], ids[USER], ids["<|message_system|>"], ids[TOOL]},
                             svc.stop_ids)
        self.assertNotIn(ids[END], svc.stop_ids)                         # (it ends every block)
        self.assertNotIn(ids[MODEL], svc.stop_ids)

    def test_loop_guard_sees_the_calls(self):
        self.assertTrue(loop_guard._TOOL_OPEN.search(MODEL + "get_weather" + CALL))
        self.assertTrue(loop_guard._TOOL_CLOSE.search("}}" + END))
        self.assertIsNone(loop_guard._TOOL_OPEN.search(MODEL + TEXT + "no call here"))
        svc, _, tok = service("x")
        guard = loop_guard.ToolSafeGuard(piece=lambda t: tok.decode([t]))
        seen = [guard._follow(t) for t in tok.encode(MODEL + TEXT + "a" + END + MODEL + "f" + CALL + "{}" + END + "b",
                                                    parse_special=True)]
        self.assertEqual(seen, [False] * 4 + [False, False, True, True, True, True, False])

    def test_loop_guard_suffixes(self):
        svc, _, tok = service("x")
        flat = [t["function"] for t in TOOLS]
        ids, thinks = svc._keep_suffix(flat, {})
        self.assertFalse(thinks)
        self.assertEqual(ids[:2], [tok.special_tokens[EOS], tok.special_tokens[USER]])   # (after its own END)
        key = ("get_weather", loop_guard.args_key({"city": "Paris"}))
        out = svc._block_suffixes({key: loop_guard.ToolRepeat("get_weather", 3)}, flat, {})
        self.assertIsNotNone(out)
        _, ids, thinks = out[key]
        self.assertFalse(thinks)
        self.assertEqual(ids[:2], [tok.special_tokens[EOS], tok.special_tokens[TOOL]])
        self.assertIn(b"get_weather", bytes(t for t in ids if t < 256))

    def test_a_tool_results_picture_is_a_note(self):
        svc, eng, tok = service(MODEL + TEXT + "ok" + END)
        self.assertIsNone(svc.text_only())                               # (the CUDA build: pictures a setup's choice)
        eng.info = {"engine": "ik2", "engine_kind": "ik2-hip"}          # (the AMD build's INFO)
        self.assertEqual(svc.text_only(), server.INKLING_AMD_TEXT_ONLY)
        msgs, tools, kw = openai_to_messages({"messages": ROUND, "tools": TOOLS})
        ids, _, _ = svc.prepare(msgs, tools, kw, 100)                    # (no error: the agent's turn goes on)
        self.assertIn(server.HY4_PICTURE_NOTE, tok.decode(ids))
        svc.vision = object()                                            # (its encoder set up: pictures read)
        self.assertIsNone(svc.text_only())


if __name__ == "__main__":
    unittest.main()
