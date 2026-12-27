"""Comprehensive End-to-End integration test for AIRE."""

from __future__ import annotations

import asyncio
import json
import time
import uuid

import httpx
import websockets

BASE = "http://127.0.0.1:8000"
WS_BASE = "ws://127.0.0.1:8000"


async def main() -> None:
    suffix = uuid.uuid4().hex[:6]
    admin_user = f"admin_{suffix}"
    normal_user = f"member_{suffix}"

    async with httpx.AsyncClient(base_url=BASE, timeout=45.0) as c1, httpx.AsyncClient(
        base_url=BASE, timeout=45.0
    ) as c2:
        print("=== [1] Health & Bootstrap ===")
        r = await c1.get("/api/health")
        assert r.status_code == 200 and r.json()["status"] == "ok", r.text
        bs = (await c1.get("/api/auth/bootstrap")).json()
        print("bootstrap:", bs)

        print("=== [2] Multi-User Registration & Login ===")
        r1 = await c1.post(
            "/api/auth/register",
            json={"username": admin_user, "password": "password123", "display_name": "测试用户1"},
        )
        assert r1.status_code == 200, r1.text
        u1 = r1.json()["user"]
        tok1 = r1.json()["token"]
        print(f"Registered user1: {u1['username']} role={u1['role']}")

        r2 = await c2.post(
            "/api/auth/register",
            json={"username": normal_user, "password": "password123", "display_name": "测试用户2"},
        )
        assert r2.status_code == 200, r2.text
        u2 = r2.json()["user"]
        print(f"Registered user2: {u2['username']} role={u2['role']}")
        assert u2["role"] == "user"

        print("=== [3] Local Models Health via Backend ===")
        mh = (await c1.get("/api/system/models-health")).json()
        print("models-health:", json.dumps(mh, ensure_ascii=False))
        for k in ("asr", "tts", "jev"):
            assert mh["services"][k]["status"] == "ok", f"{k} not ok: {mh}"

        print("=== [4] Personas & Voice Clone Preview ===")
        personas1 = (await c1.get("/api/personas")).json()["personas"]
        assert len(personas1) >= 4
        p_id = personas1[0]["id"]
        print(f"User1 seeded {len(personas1)} personas, default={personas1[0]['name']}")

        prev = await c1.get(f"/api/personas/{p_id}/voice-preview", params={"text": "你好，音色测试通过。"})
        assert prev.status_code == 200 and len(prev.content) > 4000, f"preview failed: {prev.status_code}"
        print(f"Voice preview WAV ok: {len(prev.content)} bytes")

        # Verify user1 can upload a custom voice clip & auto-transcribe via ASR
        vc_res = await c1.post(
            f"/api/personas/{p_id}/voice-clone",
            files={"file": ("sample.wav", prev.content, "audio/wav")},
            data={"ref_text": ""},
        )
        assert vc_res.status_code == 200, vc_res.text
        vc_json = vc_res.json()
        print(f"Voice clone upload ok: auto_text={vc_json['auto_transcribed_text']!r} cached={vc_json['tts_cached']}")

        print("=== [5] Knowledge Base Upload, Indexing & Multi-User Isolation ===")
        kb1 = (await c1.post("/api/kbs", json={"name": "架构知识库", "description": "测试文档"})).json()["kb"]
        sample_doc = (
            "AIRE 是一套全双工具身语音智能体平台。\n\n"
            "核心代号为 Project Aurora，使用 Qwen3-ASR-0.6B 做本地语音识别，"
            "使用 Qwen3-TTS-12Hz-0.6B-Base 做三秒音色克隆，并使用本地 SocialJev 模型在毫秒级完成话轮打断与意图路由。"
        ).encode("utf-8")
        up = await c1.post(
            f"/api/kbs/{kb1['id']}/upload",
            files={"file": ("aurora_spec.md", sample_doc, "text/markdown")},
        )
        assert up.status_code == 200, up.text
        doc_id = up.json()["document"]["id"]

        # Wait for async background indexing
        for _ in range(30):
            docs = (await c1.get(f"/api/kbs/{kb1['id']}/documents")).json()["documents"]
            st = docs[0]["status"]
            if st == "ready":
                break
            if st == "error":
                raise RuntimeError(f"KB ingest failed: {docs[0]}")
            await asyncio.sleep(0.5)
        else:
            raise TimeoutError("KB ingest timed out")

        hits1 = (
            await c1.post("/api/kbs/search", json={"query": "Project Aurora 用什么做音色克隆", "kb_ids": [kb1["id"]]})
        ).json()["hits"]
        assert len(hits1) >= 1 and "Qwen3-TTS" in hits1[0]["content"], hits1
        print(f"Hybrid RAG recall ok: top score={hits1[0]['score']} file={hits1[0]['filename']}")

        # Verify strict multi-user isolation: user2 must NOT see user1's KB or hits
        kbs2 = (await c2.get("/api/kbs")).json()["kbs"]
        assert all(k["id"] != kb1["id"] for k in kbs2), "Multi-user KB isolation violated!"
        hits2 = (
            await c2.post("/api/kbs/search", json={"query": "Project Aurora", "kb_ids": []})
        ).json()["hits"]
        assert len(hits2) == 0, f"Multi-user RAG leak: {hits2}"
        print("Multi-user KB & RAG isolation verified!")

        print("=== [6] Memory CRUD & Isolation ===")
        mem1 = (
            await c1.post(
                "/api/memories",
                json={"content": "用户住在上海，喜欢极简高效回复", "category": "profile", "pinned": True},
            )
        ).json()["memory"]
        mems2 = (await c2.get("/api/memories")).json()["memories"]
        assert len(mems2) == 0, "Multi-user memory isolation violated!"
        print(f"Memory CRUD & isolation verified (id={mem1['id']})")

        print("=== [7] Whitelist Tools, Plugin, HTTP Tool & Skill Pipeline ===")
        tools1 = (await c1.get("/api/tools")).json()["tools"]
        tool_names = {t["name"] for t in tools1}
        assert "web_search" in tool_names and "search_knowledge_base" in tool_names and "safe_calculator" in tool_names
        assert not any("shell" in n or "bash" in n for n in tool_names), "Unexpected host shell tool!"
        print(f"Whitelisted tools verified ({len(tool_names)} tools): {sorted(tool_names)}")

        # Non-admin must be blocked from stdio MCP
        mcp_deny = await c2.post(
            "/api/tools/mcp",
            json={"name": "bad_stdio", "transport": "stdio", "command": "echo", "args": ["hi"]},
        )
        assert mcp_deny.status_code == 403, f"Expected 403 for member stdio MCP, got {mcp_deny.status_code}"
        print("Non-admin stdio MCP security gate verified (403)!")

        # Create reusable pipeline
        pl = await c1.post(
            "/api/tools/pipelines",
            json={
                "name": "kb_and_time",
                "description": "并行查时间与知识库",
                "trigger_hint": "检查项目资料和时间",
                "steps": [
                    {"id": "t1", "tool_name": "get_current_time", "args_template": {}, "depends_on": []},
                    {"id": "k1", "tool_name": "search_knowledge_base", "args_template": {"query": "{{input}}"}, "depends_on": []},
                ],
            },
        )
        assert pl.status_code == 200, pl.text
        tools1_after = {t["name"] for t in (await c1.get("/api/tools")).json()["tools"]}
        assert "pipeline_kb_and_time" in tools1_after
        print("Skill Pipeline created & registered as tool: pipeline_kb_and_time")

        print("=== [8] WebSocket Full-Duplex Handshake + Jev Decision + Manual Barge-In ===")
        async with websockets.connect(f"{WS_BASE}/ws/voice?token={tok1}") as ws:
            ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            assert ready["type"] == "session.ready", ready
            print(f"WS session.ready: conv={ready['conversation_id']} sr={ready['sample_rate']}")

            # Send a text message (triggers Jev intent routing + assistant turn even without API key)
            await ws.send(json.dumps({"type": "text.send", "content": "查一下我上传的知识库里 Project Aurora 的细节", "speak_reply": False}))
            got_jev = False
            got_done = False
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 15.0:
                raw = await asyncio.wait_for(ws.recv(), timeout=10)
                if isinstance(raw, bytes):
                    continue
                ev = json.loads(raw)
                if ev["type"] == "jev.decision":
                    got_jev = True
                    print(f"WS Jev decision: route={ev['resolved'].get('route')} latency={ev['latency_ms']}ms")
                elif ev["type"] == "assistant.done":
                    got_done = True
                    print(f"WS assistant.done: route={ev['route']} text={ev['text'][:80]!r}")
                    break
            assert got_jev and got_done, f"WS flow incomplete: jev={got_jev}, done={got_done}"

            # Test manual barge-in flush signal
            await ws.send(json.dumps({"type": "voice.barge_in"}))
            got_flush = False
            for _ in range(5):
                raw = await asyncio.wait_for(ws.recv(), timeout=5)
                if isinstance(raw, str):
                    ev = json.loads(raw)
                    if ev["type"] == "audio.flush":
                        got_flush = True
                        print(f"WS audio.flush verified: {ev}")
                        break
            assert got_flush

        # Clean up test accounts/data by deleting test KB & memory (leave DB clean)
        await c1.delete(f"/api/kbs/{kb1['id']}")
        await c1.delete(f"/api/memories/{mem1['id']}")

    print("\n=== ALL E2E TESTS PASSED ===")


if __name__ == "__main__":
    asyncio.run(main())
