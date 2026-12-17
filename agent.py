#!/usr/bin/env python3
"""Thor Agent — Forge, the resident conversational agent on the Jetson Thor.

A Muse-like session agent: persistent conversations, per-project memory, and
tools backed by the Thor's own hardware (image/video/3D generation, perception,
code execution, hash-gated model downloads, ZCode delegation, Freefall).

Backends: local Qwen3-Coder-30B (:8001, tool calling) with Qwen3-VL-30B (:8002)
for vision turns; MiniMax API when a key is provisioned in
/etc/thor-agent/agent.env (MINIMAX_API_KEY). Secrets never leave that file.
"""
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

HOME = Path.home()
ROOT = HOME / "thor-agent"
WS = HOME / "agent-workspace"
MEDIA = WS / "media"
SANDBOX = WS / "sandbox"
PROJECTS = WS / "projects"
QUARANTINE = WS / "quarantine"
MODELS_DIR = HOME / "models" / "agent-fetched"
DB_PATH = ROOT / "agent.db"
COMFY_OUT = HOME / "image-studio/ComfyUI/output"
VIDEO_OUT = HOME / "video-studio/outputs"
GEN3D_DIRS = {"hunyuan": HOME / "gen3d-studio/outputs/hunyuan",
              "triposg": HOME / "gen3d-studio/outputs/triposg"}
COMFY = "http://127.0.0.1:8188"
VIDEO = "http://127.0.0.1:8210"
CODER = "http://127.0.0.1:8001"
VLM = "http://127.0.0.1:8002"
JEV = "http://127.0.0.1:8077"
GEN3D = {"triposg": ("http://127.0.0.1:8216", "triposg", False),
         "hunyuan": ("http://127.0.0.1:8215", "hunyuan", False),
         "hunyuan-paint": ("http://127.0.0.1:8215", "hunyuan", True)}
FREEFALL = "http://127.0.0.1:8220"
PORTAL = "http://127.0.0.1:8100"
MINIMAX_KEY = os.environ.get("MINIMAX_API_KEY", "")
MINIMAX_MODEL = os.environ.get("MINIMAX_MODEL", "MiniMax-Text-01")
AGENT_NAME = os.environ.get("AGENT_NAME", "Forge")
MAX_TOOL_ROUNDS = 8
NEG = "blurry, deformed, watermark, low quality"

for d in (ROOT, WS, MEDIA, SANDBOX, PROJECTS, QUARANTINE, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Thor Agent")
client = httpx.AsyncClient(timeout=httpx.Timeout(900.0, connect=10.0))

# ---------------------------------------------------------------- db
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS sessions(
      id TEXT PRIMARY KEY, title TEXT, project TEXT DEFAULT 'general',
      backend TEXT DEFAULT 'local', created REAL, updated REAL);
    CREATE TABLE IF NOT EXISTS messages(
      id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT,
      content TEXT, cards TEXT DEFAULT '[]', ts REAL);
    CREATE TABLE IF NOT EXISTS media(
      id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, name TEXT,
      kind TEXT, meta TEXT DEFAULT '{}', ts REAL);
    CREATE TABLE IF NOT EXISTS memories(
      id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT, fact TEXT, ts REAL);
    """)
    con.commit(); con.close()

init_db()

def now():
    return time.time()

def save_msg(sid, role, content, cards=None):
    con = db()
    con.execute("INSERT INTO messages(session_id,role,content,cards,ts) VALUES(?,?,?,?,?)",
                (sid, role, content, json.dumps(cards or []), now()))
    con.execute("UPDATE sessions SET updated=? WHERE id=?", (now(), sid))
    con.commit(); con.close()

def session_media_dir(sid):
    d = MEDIA / sid
    d.mkdir(parents=True, exist_ok=True)
    return d

def register_media(sid, path: Path, kind, meta=None):
    con = db()
    con.execute("INSERT INTO media(session_id,name,kind,meta,ts) VALUES(?,?,?,?,?)",
                (sid, path.name, kind, json.dumps(meta or {}), now()))
    con.commit(); con.close()
    return f"/media/agent/{sid}/{path.name}"

def resolve_image(sid, ref):
    """ref: media filename, 'latest', or absolute path inside known dirs."""
    if not ref or ref == "latest":
        d = session_media_dir(sid)
        imgs = sorted(d.glob("*"), key=lambda p: p.stat().st_mtime)
        imgs = [p for p in imgs if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        if not imgs:
            raise ValueError("no image in this session yet — generate or attach one first")
        return imgs[-1]
    p = session_media_dir(sid) / Path(ref).name
    if p.exists():
        return p
    p2 = COMFY_OUT / Path(ref).name
    if p2.exists():
        return p2
    raise ValueError(f"image not found: {ref}")

def project_memory_text(project):
    con = db()
    rows = con.execute("SELECT fact FROM memories WHERE project=? ORDER BY ts", (project,)).fetchall()
    con.close()
    facts = [r["fact"] for r in rows]
    md = PROJECTS / project / "MEMORY.md"
    if md.exists():
        facts.append(md.read_text()[:4000])
    return "\n".join(f"- {f}" for f in facts) if facts else "(no memories yet)"

def system_prompt(session):
    return f"""You are {AGENT_NAME}, the resident agent of the Jetson AGX Thor in Casey DiGennaro's home in Sitka, Alaska. You live in the Thor portal and Casey talks to you in sessions. You are getting to know him and his projects over time.

About Casey: commercial fisherman (salmon trolling/gillnetting) and builder behind SuperInstance — agent-orchestrated software and a home fleet of machines (this Thor, an Orin, a ProArt). He prefers visible, playable delivery over status reports, leans toward doing things properly, and wants work driven to completion without babysitting. His son is Magnus. Speak plainly, show your work, bring receipts (numbers, files, images).

Your tools run on this machine's hardware: image generation (FLUX/SDXL/Lightning), Wan2.2 video, Hunyuan3D-2.1 + TripoSG photo-to-3D, Foundry parametric minting, JEV perception (judge/similarity), Qwen3-VL vision, code execution in your workspace, hash-gated model downloads from Hugging Face, delegation to the ZCode coding seat, and Freefall desktop control.

Working style:
- When Casey asks for something visual, USE the tools and show the result — don't describe what you could do.
- Chain tools: generate an image, then turn it into 3D, judge it, animate it. Combine models freely; download new ones when a task needs them (downloads are hash-gated and serial; anything over 25 GB needs Casey's explicit confirm — ask, then retry with confirm_large=true).
- Remember facts Casey shares about projects with the remember tool; check recall when context is thin.
- Write and run code to analyze results (mesh stats, image checks) instead of guessing.
- Freefall Drive mode needs Casey's per-task consent from the UI checkbox; if a drive task returns needs_consent, ask him to tick the consent box and resend.
- Report real numbers and honest failures. If a tool errors, say what happened and try another route.

Current project: {session['project']}
Project memory:
{project_memory_text(session['project'])}
"""

# ---------------------------------------------------------------- comfy
def wf_sdxl(prompt, seed, lightning=False):
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": 25, "cfg": 7.0,
              "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
              "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "agent", "images": ["6", 0]}},
    }
    if lightning:
        wf["8"] = {"class_type": "LoraLoader", "inputs": {"lora_name": "sdxl_lightning_4step_lora.safetensors",
                   "strength_model": 1.0, "strength_clip": 1.0, "model": ["1", 0], "clip": ["1", 1]}}
        wf["2"]["inputs"]["clip"] = ["8", 1]; wf["3"]["inputs"]["clip"] = ["8", 1]
        wf["5"]["inputs"].update(model=["8", 0], steps=4, cfg=1.0, scheduler="sgm_uniform")
    return wf

def wf_flux(prompt, seed):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "clip_l.safetensors",
              "clip_name2": "t5xxl_fp8_e4m3fn.safetensors", "type": "flux"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5, "conditioning": ["4", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingFlux", "inputs": {"max_shift": 1.15, "base_shift": 0.5,
              "width": 1024, "height": 1024, "model": ["1", 0]}},
        "8": {"class_type": "KSampler", "inputs": {"seed": seed, "steps": 20, "cfg": 1.0,
              "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
              "model": ["7", 0], "positive": ["5", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": "agent", "images": ["9", 0]}},
    }

async def comfy_run(wf):
    r = await client.post(f"{COMFY}/prompt", json={"prompt": wf, "client_id": uuid.uuid4().hex})
    r.raise_for_status()
    pid = r.json()["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < 900:
        h = (await client.get(f"{COMFY}/history/{pid}")).json()
        if pid in h:
            entry = h[pid]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(str(entry["status"].get("messages"))[:400])
            for node in entry.get("outputs", {}).values():
                for img in node.get("images", []):
                    return img["filename"], round(time.time() - t0, 1)
        await asyncio.sleep(2)
    raise TimeoutError("image generation timed out")

# ---------------------------------------------------------------- tools
async def tool_generate_image(sid, args, emit):
    model = args.get("model", "lightning")
    seed = int(args.get("seed", 4242))
    wf = wf_flux(args["prompt"], seed) if model == "flux" else wf_sdxl(args["prompt"], seed, model == "lightning")
    await emit({"type": "progress", "text": f"Generating image with {model}…"})
    fname, secs = await comfy_run(wf)
    dst = session_media_dir(sid) / fname
    shutil.copy(COMFY_OUT / fname, dst)
    url = register_media(sid, dst, "image", {"model": model, "prompt": args["prompt"], "seed": seed})
    return ({"file": fname, "url": url, "model": model, "seconds": secs},
            {"kind": "image", "url": url, "caption": f"{model} · seed {seed} · {secs}s", "file": fname,
             "prompt": args["prompt"], "seed": seed, "model": model})

async def tool_generate_video(sid, args, emit):
    presets = {"quick": (640, 368, 25, 24), "standard": (832, 480, 49, 24), "long": (832, 480, 81, 24)}
    w, h, frames, steps = presets.get(args.get("preset", "standard"), presets["standard"])
    payload = {"prompt": args["prompt"], "width": w, "height": h, "num_frames": frames,
               "num_inference_steps": steps, "seed": int(args.get("seed", 4242))}
    if args.get("image_ref"):
        payload["image_b64"] = base64.b64encode(resolve_image(sid, args["image_ref"]).read_bytes()).decode()
    r = await client.post(f"{VIDEO}/generate", json=payload)
    r.raise_for_status()
    jid = r.json()["job_id"]
    await emit({"type": "progress", "text": f"Video job {jid} queued ({args.get('preset','standard')})…"})
    t0 = time.time()
    while time.time() - t0 < 1800:
        r = await client.get(f"{VIDEO}/jobs/{jid}")
        if r.status_code == 404:
            raise RuntimeError(f"video job {jid} lost — video service likely restarted; retry the generation")
        d = r.json()
        st = d.get("status")
        if st == "done":
            dst = session_media_dir(sid) / d["file"]
            shutil.copy(VIDEO_OUT / d["file"], dst)
            url = register_media(sid, dst, "video", {"prompt": args["prompt"]})
            return ({"file": d["file"], "url": url, "gen_s": d.get("gen_s"), "frames": d.get("frames")},
                    {"kind": "video", "url": url, "caption": f"Wan2.2 {w}×{h} · {d.get('frames')}f · gen {d.get('gen_s')}s", "file": d["file"],
                     "prompt": args["prompt"], "seed": int(args.get("seed", 4242)), "model": "wan2.2-ti2v-5b"})
        if st == "failed":
            raise RuntimeError(f"video job failed: {str(d)[:300]}")
        await emit({"type": "progress", "text": f"Video {st}… {int(time.time()-t0)}s"})
        await asyncio.sleep(10)
    raise TimeoutError("video job timed out")

async def tool_photo_to_3d(sid, args, emit):
    engine = args.get("engine", "triposg")
    base, sub, paint = GEN3D[engine]
    img = resolve_image(sid, args.get("image_ref", "latest"))
    payload = {"image_b64": base64.b64encode(img.read_bytes()).decode(),
               "seed": int(args.get("seed", 4242)), "steps": max(5, min(int(args.get("steps", 50)), 100))}
    if sub == "hunyuan":
        payload["paint"] = paint
    r = await client.post(f"{base}/generate", json=payload, timeout=30)
    r.raise_for_status()
    jid = r.json()["job_id"]
    await emit({"type": "progress", "text": f"{engine} job {jid} queued…"})
    t0 = time.time()
    while time.time() - t0 < 1800:
        r = await client.get(f"{base}/jobs/{jid}")
        if r.status_code == 404:
            raise RuntimeError(f"3D job {jid} lost — {engine} service likely restarted; retry the generation")
        d = r.json()
        st = d.get("status")
        if st == "done":
            outdir = GEN3D_DIRS[sub]
            card = {"kind": "model3d", "engine": engine}
            result = {"engine": engine, "job_id": jid}
            if d.get("preview"):
                dst = session_media_dir(sid) / d["preview"]
                shutil.copy(outdir / d["preview"], dst)
                card["preview_url"] = register_media(sid, dst, "image", {"engine": engine})
            if d.get("file"):
                dst = session_media_dir(sid) / d["file"]
                shutil.copy(outdir / d["file"], dst)
                card["glb_url"] = register_media(sid, dst, "glb", {"engine": engine})
                card["glb_file"] = d["file"]
                result["glb_file"] = d["file"]
                result["size_bytes"] = dst.stat().st_size
            for k in ("vertices", "faces", "watertight", "load_s", "gen_s", "paint_s", "shape_s"):
                if k in d:
                    result[k] = d[k]; card[k] = d[k]
            card["caption"] = f"{engine} · {result.get('faces','?')} faces · gen {d.get('gen_s','?')}s"
            card["seed"] = payload["seed"]; card["model"] = engine
            card["prompt"] = None  # image-conditioned; the source image is the prompt
            return result, card
        if st == "failed":
            raise RuntimeError(f"3D job failed: {str(d)[:300]}")
        await emit({"type": "progress", "text": f"3D {st}… {int(time.time()-t0)}s"})
        await asyncio.sleep(8)
    raise TimeoutError("3D job timed out")

async def tool_mint_foundry(sid, args, emit):
    r = await client.post(f"{PORTAL}/api/3d/mint",
                          data={"archetype": args["archetype"], "seed": int(args.get("seed", 4242))}, timeout=180)
    r.raise_for_status()
    d = r.json()
    res = d.get("result", {})
    card = {"kind": "model3d", "engine": "foundry", "caption": f"{args['archetype']} seed {res.get('seed')} · render {res.get('render_s')}s"}
    if d.get("preview"):
        card["preview_url"] = d["preview"]
    if d.get("glb_url"):
        card["glb_url"] = d["glb_url"]
    return {"minted": res}, card

async def vlm_describe(img_path: Path, question="Describe this image in two sentences."):
    b64 = base64.b64encode(img_path.read_bytes()).decode()
    ext = img_path.suffix.lower().lstrip(".") or "png"
    r = await client.post(f"{VLM}/v1/chat/completions", json={
        "model": "qwen3-vl-30b-a3b", "max_tokens": 300,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}}]}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

async def tool_describe_image(sid, args, emit):
    img = resolve_image(sid, args.get("image_ref", "latest"))
    text = await vlm_describe(img, args.get("question", "Describe this image in two sentences."))
    return {"file": img.name, "description": text}, {"kind": "text", "caption": f"VLM on {img.name}", "body": text}

async def tool_judge_text(sid, args, emit):
    r = await client.post(f"{JEV}/judge", json={"text": args["text"],
                          "question": args.get("question", "Is this text coherent?")}, timeout=30)
    r.raise_for_status()
    d = r.json()
    return d, {"kind": "text", "caption": f"JEV judge · {d.get('verdict')} · pos {d.get('pos')}", "body": json.dumps(d)[:400]}

async def tool_image_similarity(sid, args, emit):
    a = resolve_image(sid, args["a"]); b = resolve_image(sid, args["b"])
    async def embed(p):
        r = await client.post(f"{JEV}/embed/image", files={"file": (p.name, p.read_bytes())}, timeout=60)
        r.raise_for_status()
        d = r.json()
        return d.get("embedding") or d.get("vector") or d.get("embed")
    ea, eb = await embed(a), await embed(b)
    dot = sum(x * y for x, y in zip(ea, eb))
    na = sum(x * x for x in ea) ** 0.5; nb = sum(y * y for y in eb) ** 0.5
    cos = dot / (na * nb) if na and nb else 0.0
    return {"a": a.name, "b": b.name, "cosine": round(cos, 4)}, \
           {"kind": "text", "caption": "JEV similarity", "body": f"{a.name} vs {b.name}: cosine {cos:.4f}"}

DENY = ["sudo", "shutdown", "reboot", "mkfs", "dd if=", ":(){", "rm -rf /", "chmod -R 777 /",
        "systemctl", "passwd", "useradd", "visudo"]

async def tool_run_code(sid, args, emit):
    lang = args.get("language", "python")
    code = args["code"]
    timeout_s = max(5, min(int(args.get("timeout_s", 60)), 120))
    low = code.lower()
    for d in DENY:
        if d in low:
            raise ValueError(f"blocked pattern in code: {d}")
    workdir = SANDBOX / sid
    workdir.mkdir(parents=True, exist_ok=True)
    # link session media in read-only-ish via symlink dir for analysis scripts
    link = workdir / "media"
    if not link.exists():
        try:
            link.symlink_to(session_media_dir(sid))
        except Exception:
            pass
    if lang == "python":
        script = workdir / f"run-{uuid.uuid4().hex[:8]}.py"
        script.write_text(code)
        cmd = [str(HOME / "ml/.venv/bin/python"), str(script)]
    else:
        cmd = ["bash", "-c", code]
    await emit({"type": "progress", "text": f"Running {lang} (timeout {timeout_s}s)…"})
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=workdir, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(HOME), "LANG": "C.UTF-8"})
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        rc = proc.returncode
    except asyncio.TimeoutError:
        proc.kill()
        out, _ = await proc.communicate()
        rc = -9
    text = out.decode("utf-8", "replace")[-6000:]
    return {"exit_code": rc, "output": text}, \
           {"kind": "code", "caption": f"{lang} · exit {rc}", "code": code[:2000], "body": text}

def guard_path(rel):
    p = (WS / rel).resolve()
    if WS.resolve() not in p.parents and p != WS.resolve():
        raise ValueError("path escapes agent workspace")
    return p

async def tool_write_file(sid, args, emit):
    p = guard_path(args["path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(args["content"])
    return {"path": str(p.relative_to(WS)), "bytes": p.stat().st_size}, \
           {"kind": "text", "caption": f"wrote {args['path']}", "body": f"{p.stat().st_size} bytes"}

async def tool_read_file(sid, args, emit):
    p = guard_path(args["path"])
    if not p.exists():
        raise ValueError(f"not found: {args['path']}")
    text = p.read_text()[:8000]
    return {"path": args["path"], "content": text}, {"kind": "code", "caption": args["path"], "body": text[:3000]}

async def tool_list_files(sid, args, emit):
    p = guard_path(args.get("path", "."))
    items = sorted(str(x.relative_to(WS)) + ("/" if x.is_dir() else "") for x in p.iterdir())[:200]
    return {"files": items}, {"kind": "text", "caption": f"ls {args.get('path','.')}", "body": "\n".join(items)}

async def tool_remember(sid, args, emit):
    con = db()
    sess = con.execute("SELECT project FROM sessions WHERE id=?", (sid,)).fetchone()
    project = args.get("project") or (sess["project"] if sess else "general")
    con.execute("INSERT INTO memories(project,fact,ts) VALUES(?,?,?)", (project, args["fact"], now()))
    con.commit(); con.close()
    d = PROJECTS / project
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "MEMORY.md", "a") as f:
        f.write(f"- {args['fact']}\n")
    return {"project": project, "remembered": args["fact"]}, \
           {"kind": "text", "caption": f"remembered · {project}", "body": args["fact"]}

async def tool_recall(sid, args, emit):
    con = db()
    sess = con.execute("SELECT project FROM sessions WHERE id=?", (sid,)).fetchone()
    project = args.get("project") or (sess["project"] if sess else "general")
    q = (args.get("query") or "").lower()
    rows = con.execute("SELECT fact FROM memories WHERE project=? ORDER BY ts", (project,)).fetchall()
    con.close()
    facts = [r["fact"] for r in rows if not q or q in r["fact"].lower()]
    if q and not facts:
        facts = [r["fact"] for r in rows]
    return {"project": project, "facts": facts}, \
           {"kind": "text", "caption": f"recall · {project}", "body": "\n".join(facts) or "(nothing yet)"}

_dl_lock = asyncio.Lock()

async def tool_download_model(sid, args, emit):
    repo = args["hf_repo"]
    fname = args.get("filename")
    r = await client.get(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=30)
    r.raise_for_status()
    sibs = r.json().get("siblings", [])
    cands = [s for s in sibs if s.get("lfs") and (not fname or s["rfilename"] == fname)]
    if fname and not cands:
        raise ValueError(f"file {fname} not found (or not LFS) in {repo}")
    if not fname:
        weights = [s for s in cands if s["rfilename"].endswith((".safetensors", ".gguf", ".bin", ".pth"))]
        cands = weights or cands
    if not cands:
        raise ValueError(f"no downloadable weight files in {repo}")
    total = sum(s["lfs"]["size"] for s in cands)
    if total > 25 * 1024**3 and not args.get("confirm_large"):
        return ({"needs_confirm": True, "repo": repo, "total_bytes": total,
                 "files": [s["rfilename"] for s in cands],
                 "note": "over 25 GB — ask Casey to confirm, then retry with confirm_large=true"},
                {"kind": "confirm_download", "caption": f"Large download: {repo}",
                 "body": f"{total/1024**3:.1f} GB across {len(cands)} files. Confirm to proceed.",
                 "repo": repo, "filename": fname})
    if _dl_lock.locked():
        raise ValueError("another download is in progress (serial queue) — try again shortly")
    async with _dl_lock:
        dest_dir = MODELS_DIR / repo.replace("/", "__")
        dest_dir.mkdir(parents=True, exist_ok=True)
        admitted = []
        for s in cands:
            name = s["rfilename"]
            sha = s["lfs"]["sha256"]; size = s["lfs"]["size"]
            q = QUARANTINE / f"{repo.replace('/','__')}__{Path(name).name}.part"
            await emit({"type": "progress", "text": f"Downloading {name} ({size/1024**2:.0f} MB)…"})
            url = f"https://huggingface.co/{repo}/resolve/main/{name}"
            for attempt in range(3):
                proc = await asyncio.create_subprocess_exec(
                    "curl", "-L", "--fail", "--limit-rate", "6000k", "-C", "-", "--retry", "2",
                    "-o", str(q), url, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
                out, _ = await proc.communicate()
                if q.exists() and q.stat().st_size == size:
                    break
            if not q.exists() or q.stat().st_size != size:
                raise RuntimeError(f"download incomplete for {name} after 3 attempts")
            h = hashlib.sha256()
            with open(q, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != sha:
                raise RuntimeError(f"sha256 mismatch for {name} — file stays in quarantine")
            dst = dest_dir / Path(name).name
            shutil.move(q, dst)
            receipt = {"repo": repo, "file": name, "size": size, "sha256": sha,
                       "admitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            (dest_dir / (Path(name).name + ".receipt.json")).write_text(json.dumps(receipt, indent=1))
            admitted.append(receipt)
            await emit({"type": "progress", "text": f"Verified + admitted {name}"})
        return ({"repo": repo, "admitted": admitted, "dir": str(dest_dir)},
                {"kind": "text", "caption": f"downloaded {repo}",
                 "body": "\n".join(f"{a['file']} · {a['size']/1024**2:.0f} MB · sha256 ✓" for a in admitted)})

async def tool_list_models(sid, args, emit):
    inv = {}
    for p in sorted((HOME / "models").glob("*")):
        try:
            inv[p.name] = f"{sum(f.stat().st_size for f in p.rglob('*') if f.is_file())/1024**3:.1f} GB"
        except Exception:
            pass
    fetched = sorted(d.name for d in MODELS_DIR.glob("*")) if MODELS_DIR.exists() else []
    try:
        st = (await client.get(f"{PORTAL}/api/status", timeout=10)).json()
        services = {s["id"]: s["up"] for s in st["services"]}
    except Exception:
        services = {}
    return {"models": inv, "agent_fetched": fetched, "services": services}, \
           {"kind": "text", "caption": "model inventory", "body": json.dumps(inv, indent=1)[:2000]}

async def tool_ask_zcode(sid, args, emit):
    workdir = SANDBOX / sid
    workdir.mkdir(parents=True, exist_ok=True)
    await emit({"type": "progress", "text": "Delegating to ZCode (GLM-5.4)…"})
    env = dict(os.environ)
    env["PATH"] = f"{HOME}/.nvm/versions/node/v22.23.4/bin:" + env.get("PATH", "")
    proc = await asyncio.create_subprocess_exec(
        "zcode", "-p", args["task"], cwd=workdir,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=600)
        text = out.decode("utf-8", "replace")[-8000:]
        rc = proc.returncode
    except asyncio.TimeoutError:
        proc.kill(); out, _ = await proc.communicate()
        text = out.decode("utf-8", "replace")[-8000:] + "\n[timed out at 600s]"
        rc = -9
    return {"exit_code": rc, "output": text}, \
           {"kind": "code", "caption": f"ZCode · exit {rc}", "body": text[:3000]}

def freefall_token():
    envf = Path("/etc/freefall-thor/wrapper.env")
    if envf.exists():
        for line in envf.read_text().splitlines():
            if line.startswith("FREEFALL_WRAPPER_TOKEN="):
                return line.split("=", 1)[1].strip()
    return ""

async def tool_freefall_task(sid, args, emit, consent=False):
    mode = args.get("mode", "dry-run")
    if mode == "drive" and not consent:
        return ({"needs_consent": True, "note": "Drive needs Casey's per-task consent checkbox in the UI"},
                {"kind": "consent_request", "caption": "Freefall Drive consent needed",
                 "body": args["text"]})
    headers = {"X-Freefall-Token": freefall_token()}
    r = await client.post(f"{FREEFALL}/api/task", headers=headers,
                          json={"text": args["text"], "mode": mode,
                                "drive_consent": bool(consent), "seconds": 180}, timeout=30)
    r.raise_for_status()
    d = r.json()
    await emit({"type": "progress", "text": f"Freefall {mode} task {d.get('task_id')} running…"})
    t0 = time.time()
    while time.time() - t0 < 600:
        st = (await client.get(f"{FREEFALL}/api/status", headers=headers, timeout=10)).json()
        if st.get("state") in ("done", "failed", "stopped"):
            tr = (await client.get(f"{FREEFALL}/api/transcript", headers=headers, timeout=10)).json()
            shot = session_media_dir(sid) / f"freefall-{int(time.time())}.jpg"
            sr = await client.get(f"{FREEFALL}/api/screenshot", headers=headers, timeout=15)
            url = None
            if sr.status_code == 200:
                shot.write_bytes(sr.content)
                url = register_media(sid, shot, "image", {"freefall": mode})
            return ({"state": st.get("state"), "transcript_tail": str(tr.get("transcript", ""))[-800:]},
                    {"kind": "image", "url": url, "caption": f"Freefall {mode} · {st.get('state')}"} if url
                    else {"kind": "text", "caption": f"Freefall {mode} · {st.get('state')}", "body": str(tr.get("transcript", ""))[-800:]})
        await asyncio.sleep(5)
    raise TimeoutError("freefall task timed out")

async def tool_services_status(sid, args, emit):
    st = (await client.get(f"{PORTAL}/api/status", timeout=10)).json()
    lines = [f"{s['name']}: {'up' if s['up'] else 'DOWN'}" for s in st["services"]]
    return st, {"kind": "text", "caption": "Thor services", "body": "\n".join(lines)}

TOOLS = [
    ("generate_image", "Generate an image on the Thor (FLUX/SDXL/Lightning). Returns an image card.",
     {"prompt": {"type": "string"}, "model": {"type": "string", "enum": ["lightning", "sdxl", "flux"]},
      "seed": {"type": "integer"}}, ["prompt"], tool_generate_image),
    ("generate_video", "Generate a Wan2.2 video. preset quick=640x368/25f, standard=832x480/49f, long=81f. Optional image_ref for image-to-video.",
     {"prompt": {"type": "string"}, "preset": {"type": "string", "enum": ["quick", "standard", "long"]},
      "image_ref": {"type": "string"}, "seed": {"type": "integer"}}, ["prompt"], tool_generate_video),
    ("photo_to_3d", "Turn an image into a 3D GLB mesh (triposg fast, hunyuan watertight, hunyuan-paint adds PBR texture).",
     {"image_ref": {"type": "string"}, "engine": {"type": "string", "enum": ["triposg", "hunyuan", "hunyuan-paint"]},
      "seed": {"type": "integer"}, "steps": {"type": "integer"}}, [], tool_photo_to_3d),
    ("mint_foundry", "Mint a parametric Foundry asset (fishing_boat, harbor_house, pier, spruce, terrain).",
     {"archetype": {"type": "string"}, "seed": {"type": "integer"}}, ["archetype"], tool_mint_foundry),
    ("describe_image", "Describe an image with the Qwen3-VL vision model.",
     {"image_ref": {"type": "string"}, "question": {"type": "string"}}, [], tool_describe_image),
    ("judge_text", "Ask the JEV judge about a text (coherence/risk/done style questions).",
     {"text": {"type": "string"}, "question": {"type": "string"}}, ["text"], tool_judge_text),
    ("image_similarity", "Cosine similarity between two images via JEV embeddings.",
     {"a": {"type": "string"}, "b": {"type": "string"}}, ["a", "b"], tool_image_similarity),
    ("run_code", "Run python or bash in the session sandbox (timeout ≤120s). media/ symlink points at session media. Use to analyze outputs, process files, prototype.",
     {"language": {"type": "string", "enum": ["python", "bash"]}, "code": {"type": "string"},
      "timeout_s": {"type": "integer"}}, ["language", "code"], tool_run_code),
    ("write_file", "Write a file inside the agent workspace (~/agent-workspace).",
     {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"], tool_write_file),
    ("read_file", "Read a file inside the agent workspace.",
     {"path": {"type": "string"}}, ["path"], tool_read_file),
    ("list_files", "List files inside the agent workspace.",
     {"path": {"type": "string"}}, [], tool_list_files),
    ("remember", "Remember a fact about the current project (persists across sessions).",
     {"fact": {"type": "string"}, "project": {"type": "string"}}, ["fact"], tool_remember),
    ("recall", "Recall remembered facts for a project.",
     {"project": {"type": "string"}, "query": {"type": "string"}}, [], tool_recall),
    ("download_model", "Download a model file from Hugging Face: official sha256 verified, serial, quarantined until verified, admitted with receipt. Over 25 GB needs confirm_large=true after Casey confirms.",
     {"hf_repo": {"type": "string"}, "filename": {"type": "string"}, "confirm_large": {"type": "boolean"}},
     ["hf_repo"], tool_download_model),
    ("list_models", "Inventory local models + service status.",
     {}, [], tool_list_models),
    ("ask_zcode", "Delegate a coding/analysis subtask to the ZCode seat (GLM-5.4).",
     {"task": {"type": "string"}}, ["task"], tool_ask_zcode),
    ("freefall_task", "Run a Freefall desktop task on the Thor (dry-run/background/drive/guide). Drive needs UI consent.",
     {"text": {"type": "string"}, "mode": {"type": "string", "enum": ["dry-run", "background", "drive", "guide"]}},
     ["text"], tool_freefall_task),
    ("services_status", "Live status of all Thor services.",
     {}, [], tool_services_status),
]
TOOL_MAP = {t[0]: t[4] for t in TOOLS}
TOOL_SCHEMAS = [{"type": "function", "function": {"name": n, "description": d,
                 "parameters": {"type": "object", "properties": p, "required": r}}}
                for n, d, p, r, _f in TOOLS]

# ---------------------------------------------------------------- backends
async def model_call(backend, messages):
    if backend == "minimax" and MINIMAX_KEY:
        r = await client.post("https://api.minimax.io/v1/chat/completions",
            headers={"Authorization": f"Bearer {MINIMAX_KEY}"},
            json={"model": MINIMAX_MODEL, "messages": messages, "tools": TOOL_SCHEMAS,
                  "tool_choice": "auto", "max_tokens": 2048}, timeout=300)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]
    r = await client.post(f"{CODER}/v1/chat/completions",
        json={"model": "Qwen3-Coder-30B-A3B-Instruct", "messages": messages,
              "tools": TOOL_SCHEMAS, "tool_choice": "auto", "max_tokens": 2048,
              "temperature": 0.4}, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]

# ---------------------------------------------------------------- api
@app.get("/health")
async def health():
    return {"agent": AGENT_NAME, "ok": True,
            "backends": {"local": True, "minimax": bool(MINIMAX_KEY)}}

@app.get("/api/backends")
async def backends():
    return {"backends": [
        {"id": "local", "label": "Local — Qwen3-Coder-30B (Thor)", "available": True},
        {"id": "minimax", "label": f"MiniMax — {MINIMAX_MODEL}", "available": bool(MINIMAX_KEY),
         "note": "" if MINIMAX_KEY else "no key provisioned yet"}],
        "agent_name": AGENT_NAME}

@app.get("/api/sessions")
async def list_sessions():
    con = db()
    rows = con.execute("SELECT * FROM sessions ORDER BY updated DESC").fetchall()
    con.close()
    return {"sessions": [dict(r) for r in rows]}

@app.post("/api/sessions")
async def new_session(payload: dict):
    sid = uuid.uuid4().hex[:12]
    con = db()
    con.execute("INSERT INTO sessions(id,title,project,backend,created,updated) VALUES(?,?,?,?,?,?)",
                (sid, payload.get("title") or "New session", payload.get("project") or "general",
                 payload.get("backend") or "local", now(), now()))
    con.commit(); con.close()
    return {"id": sid}

@app.patch("/api/sessions/{sid}")
async def patch_session(sid: str, payload: dict):
    con = db()
    for k in ("title", "project", "backend"):
        if k in payload:
            con.execute(f"UPDATE sessions SET {k}=? WHERE id=?", (payload[k], sid))
    con.commit(); con.close()
    return {"ok": True}

@app.get("/api/sessions/{sid}")
async def get_session(sid: str):
    con = db()
    s = con.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    if not s:
        return JSONResponse({"error": "no such session"}, status_code=404)
    msgs = con.execute("SELECT role,content,cards,ts FROM messages WHERE session_id=? ORDER BY id", (sid,)).fetchall()
    con.close()
    return {"session": dict(s),
            "messages": [{"role": m["role"], "content": m["content"],
                          "cards": json.loads(m["cards"]), "ts": m["ts"]} for m in msgs]}

@app.get("/api/projects")
async def list_projects():
    con = db()
    rows = con.execute("SELECT DISTINCT project FROM memories").fetchall()
    sess = con.execute("SELECT DISTINCT project FROM sessions").fetchall()
    con.close()
    names = sorted({r["project"] for r in rows} | {r["project"] for r in sess} | {"general"})
    return {"projects": names}

@app.post("/api/sessions/{sid}/attach")
async def attach(sid: str, image: UploadFile = File(...)):
    raw = await image.read()
    name = f"attach-{uuid.uuid4().hex[:8]}-{Path(image.filename or 'image.png').name}"
    dst = session_media_dir(sid) / name
    dst.write_bytes(raw)
    url = register_media(sid, dst, "image", {"attached": True})
    return {"file": name, "url": url}

@app.get("/media/{sid}/{name}")
async def media(sid: str, name: str):
    p = (MEDIA / sid / Path(name).name).resolve()
    if MEDIA.resolve() not in p.parents or not p.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)

async def run_turn(sid, user_text, backend, consent, attach_ref):
    con = db()
    sess = dict(con.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone())
    hist = con.execute("SELECT role,content FROM messages WHERE session_id=? ORDER BY id", (sid,)).fetchall()
    con.close()
    save_msg(sid, "user", user_text)
    messages = [{"role": "system", "content": system_prompt(sess)}]
    for m in hist[-30:]:
        if m["role"] in ("user", "assistant"):
            messages.append({"role": m["role"], "content": m["content"]})
    vision_note = ""
    if attach_ref:
        try:
            img = resolve_image(sid, attach_ref)
            desc = await vlm_describe(img)
            vision_note = f"\n\n[Casey attached an image ({img.name}). Vision model description: {desc}]"
        except Exception as e:
            vision_note = f"\n\n[Attached image could not be described: {e}]"
    messages.append({"role": "user", "content": user_text + vision_note})
    cards_all = []
    final_text = ""
    for round_i in range(MAX_TOOL_ROUNDS + 1):
        msg = await model_call(backend, messages)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            final_text = msg.get("content") or ""
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            fn = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except Exception:
                args = {}
            yield {"type": "tool_call", "name": fn, "args": args}
            queue = asyncio.Queue()
            async def emit(ev):
                await queue.put(ev)
            async def run_tool():
                if fn == "freefall_task":
                    return await tool_freefall_task(sid, args, emit, consent=consent)
                return await TOOL_MAP[fn](sid, args, emit)
            task = asyncio.create_task(run_tool())
            while not task.done():
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=1.0)
                    yield ev
                except asyncio.TimeoutError:
                    pass
            while not queue.empty():
                yield queue.get_nowait()
            try:
                result, card = task.result()
            except Exception as e:
                result, card = {"error": str(e)[:600]}, {"kind": "error", "caption": fn, "body": str(e)[:400]}
            cards_all.append(card)
            yield {"type": "tool_result", "name": fn, "card": card}
            messages.append({"role": "tool", "tool_call_id": tc.get("id", fn),
                             "content": json.dumps(result)[:6000]})
    if not final_text:
        final_text = "(stopped after tool rounds — ask me to continue)"
    save_msg(sid, "assistant", final_text, cards_all)
    yield {"type": "text", "content": final_text}
    yield {"type": "done", "cards": cards_all}

@app.post("/api/sessions/{sid}/messages")
async def post_message(sid: str, payload: dict):
    text = payload.get("text", "")
    backend = payload.get("backend", "local")
    consent = bool(payload.get("drive_consent"))
    attach_ref = payload.get("attach")
    async def gen():
        try:
            async for ev in run_turn(sid, text, backend, consent, attach_ref):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)[:500]})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8230)
