# Thor Agent — Forge

A Muse-like conversational agent living on the Jetson AGX Thor, served through
the Thor Portal at **http://thor.local/agent**. Casey talks to Forge in
persistent sessions; Forge remembers his projects across sessions and works
with the Thor's whole toolbox.

Built 2026-12-16 at Casey's direction: "make the portal have a muse like
interface where I can talk to an agent who is in a session and I can get to
know him and he can get to know my project as we iterate back and forth with
various tools."

## Architecture

- `agent.py` — FastAPI service on :8230 (systemd `thor-agent`, boot-enabled).
  Portal proxies it server-side at `/agent` + `/api/agent/*` (one origin).
- **Brains:** local Qwen3-Coder-30B (:8001, tool calling) by default;
  Qwen3-VL-30B (:8002) describes attached images into context. MiniMax API
  backend slot (`MINIMAX_API_KEY` in `/etc/thor-agent/agent.env`, chmod 640 —
  never in this repo); provisioning pending a Thor desktop session for the
  platform sign-in.
- **Sessions:** sqlite (`~/thor-agent/agent.db`): sessions, messages, tool
  cards, media registry, memories. Streaming via SSE (progress events during
  long tool runs). Sessions survive service restarts.
- **Project memory:** `remember`/`recall` tools; facts land in sqlite and in
  `~/agent-workspace/projects/<name>/MEMORY.md`, injected into the system
  prompt so Forge knows the project in every new session.
- **Persona:** "Forge" (rename via `AGENT_NAME` in agent.env). System prompt
  carries Casey context: Sitka fisherman/builder, SuperInstance, visible
  playable delivery, do-it-properly lean.

## Tools

| Tool | Backed by |
|---|---|
| generate_image | ComfyUI :8188 (FLUX.1-dev / SDXL / SDXL Lightning) |
| generate_video | Wan2.2 studio :8210 (quick 640×368/25f, standard 832×480/49f, long 81f; 24 steps) |
| photo_to_3d | Hunyuan3D-2.1 :8215 (shape / +PBR paint), TripoSG :8216 |
| mint_foundry | Foundry parametric mint via portal |
| describe_image | Qwen3-VL-30B :8002 |
| judge_text / image_similarity | JEV rack :8077 |
| run_code | python/bash in `~/agent-workspace/sandbox/<session>/`, ≤120 s, denylist, no sudo |
| write/read/list files | path-guarded to `~/agent-workspace/` |
| download_model | HF API sha256 → serial single-stream curl ≤6 MB/s → quarantine → verify → admit to `~/models/agent-fetched/` with receipt; >25 GB needs Casey's confirm |
| list_models / services_status | local inventory + portal sweep |
| ask_zcode | ZCode seat (GLM-5.4) headless delegation |
| freefall_task | Freefall wrapper :8220; Drive requires per-task UI consent |
| remember / recall | per-project persistent memory |

Tool results render as cards in the chat: images inline, videos embedded,
GLB preview + download, code + output, consent/confirm prompts.

## Safety gates

- Downloads: official sha256 first, quarantine until verified, one at a
  time, receipts beside admitted files; oversized (>25 GB) refused without
  explicit confirm.
- Code: sandboxed workspace dir, timeout, output cap, denylist
  (sudo/systemctl/shutdown/...), no writes outside the workspace via file
  tools.
- Freefall Drive: consent comes only from the UI checkbox per task; the
  agent cannot self-consent.
- Secrets: backend keys live only in `/etc/thor-agent/agent.env` (640);
  never in chat, logs, or repos. Tool errors return to the model as
  observations.

## Proof (2026-12-16, through the portal API from the LAN IP)

- Session A: generated a lightning image (4.0 s), chained unprompted into
  Hunyuan 3D (349,786 faces), described it with the VLM, remembered the
  "Aurora" project fact; then TripoSG (1,078,970 faces, 26.6 s), JEV judge
  (lean, pos 0.5878), and a run_code GLB analysis that recovered from two
  wrong paths and reported 539,699 verts / 1,078,970 faces — matching the
  service stats.
- Session B (fresh): recalled the Aurora project from memory unprompted.
- download_model: `sentence-transformers/all-MiniLM-L6-v2` model.safetensors
  (90,868,376 B) admitted with sha256 `53aa5117…` receipt; a 262.7 GB
  Llama-3.1-70B request correctly refused pending confirm.
- Sessions + cards intact across a `thor-agent` restart.

## Files

- `agent.py` — the service
- `thor-agent.service` — systemd unit (env at `/etc/thor-agent/agent.env`)
- Portal side lives in SI-Thor/thor-portal (`/agent` page + proxy routes).
