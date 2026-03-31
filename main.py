"""
ShapeX — AI-powered Parametric CAD Engine
Main FastAPI application.

Pages:
  GET  /                    → Landing page (intro + go to projects)
  GET  /projects            → Projects dashboard (create/open)
  GET  /workspace/{id}      → AutoCAD-like 3D workspace

API:
  POST /generate            → Prompt → Shape → Image
  POST /generate/stl        → Prompt → STL download
  POST /execute-dsl         → Raw DSL → Image
  POST /validate            → Validate DSL only
  GET  /health              → Health check
  GET  /ai-status           → AI status
  CRUD /api/projects/...    → Project management

Run: python -m uvicorn main:app --reload --port 8080
"""
import sys
import os

# Force UTF-8 on Windows to avoid 'charmap' codec errors
if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional
import base64
import io
import traceback

from dotenv import load_dotenv
load_dotenv()

from app.ai.interpreter import interpret_prompt
from app.dsl.validator import validate_dsl
from app.geometry.shapes import execute_dsl, render_shape, generate_stl_bytes, generate_threejs_mesh
from app.projects import (
    Project, ShapeEntry, save_project, load_project,
    list_projects, delete_project, add_shape_to_project, remove_shape_from_project,
)

app = FastAPI(title="ShapeX", version="3.0.0")

# ─── Models ────────────────────────────────────────────────────────────────

class PromptRequest(BaseModel):
    prompt: str
    use_ai: Optional[bool] = None

class ShapeResponse(BaseModel):
    status: str
    description: str
    dsl: dict
    image_base64: str

class DSLRequest(BaseModel):
    dsl_json: str

class CreateProjectRequest(BaseModel):
    name: str

class AddShapeRequest(BaseModel):
    prompt: str
    description: str
    dsl: dict
    image_base64: str

# ─── Shape API ─────────────────────────────────────────────────────────────

@app.post("/generate", response_model=ShapeResponse)
def generate_shape(request: PromptRequest):
    try:
        dsl_json = interpret_prompt(request.prompt, use_ai=request.use_ai)
        script = validate_dsl(dsl_json)
        shape_result = execute_dsl(script)
        img_bytes = render_shape(shape_result)
        img_b64 = base64.b64encode(img_bytes).decode()
        return ShapeResponse(status="success", description=shape_result.description,
                             dsl=script.model_dump(), image_base64=img_b64)
    except ValueError as e:
        raise HTTPException(400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, detail=f"{type(e).__name__}: {e}")

@app.post("/generate/stl")
def generate_stl(request: PromptRequest):
    try:
        dsl_json = interpret_prompt(request.prompt, use_ai=request.use_ai)
        script = validate_dsl(dsl_json)
        shape_result = execute_dsl(script)
        stl_bytes = generate_stl_bytes(shape_result)
        return StreamingResponse(io.BytesIO(stl_bytes), media_type="application/octet-stream",
                                 headers={"Content-Disposition": f"attachment; filename={shape_result.shape_type}.stl"})
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Error: {e}")

@app.post("/execute-dsl", response_model=ShapeResponse)
def execute_raw_dsl(request: DSLRequest):
    try:
        script = validate_dsl(request.dsl_json)
        shape_result = execute_dsl(script)
        img_bytes = render_shape(shape_result)
        img_b64 = base64.b64encode(img_bytes).decode()
        return ShapeResponse(status="success", description=shape_result.description,
                             dsl=script.model_dump(), image_base64=img_b64)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Error: {e}")

@app.post("/validate")
def validate_only(request: DSLRequest):
    try:
        script = validate_dsl(request.dsl_json)
        return {"status": "valid", "parsed": script.model_dump()}
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/health")
def health():
    return {"status": "ok", "version": "3.0.0"}

@app.post("/api/mesh")
def api_get_mesh(request: PromptRequest):
    """Generate 3D mesh data (vertices+indices) for Three.js rendering."""
    try:
        dsl_json = interpret_prompt(request.prompt, use_ai=request.use_ai)
        script = validate_dsl(dsl_json)
        shape_result = execute_dsl(script)
        mesh_data = generate_threejs_mesh(shape_result)
        return mesh_data
    except ValueError as e:
        raise HTTPException(400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, detail=f"{type(e).__name__}: {e}")

@app.get("/ai-status")
def ai_status():
    import os
    api_key = os.getenv("OPENAI_API_KEY", "")
    has_key = bool(api_key and len(api_key) > 5)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    # Quick check: try a minimal API call to see if quota is available
    quota_ok = False
    error_msg = None
    if has_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            # Use a tiny models.list call to check auth + quota
            client.models.list()
            quota_ok = True
        except Exception as e:
            error_msg = str(e)
            if "insufficient_quota" in error_msg.lower() or "429" in error_msg:
                quota_ok = False
                error_msg = "API key valid but quota exhausted. Add credits at https://platform.openai.com/settings/organization/billing/overview"
            elif "auth" in error_msg.lower() or "401" in error_msg:
                quota_ok = False
                error_msg = "API key is invalid or revoked."
            else:
                quota_ok = False
                error_msg = f"Connection error: {error_msg[:100]}"
    # Check for fine-tuned model
    ft_model = None
    try:
        from app.ai.interpreter import _get_finetuned_model
        ft_model = _get_finetuned_model()
    except Exception:
        pass

    # Check Gemini
    gemini_status = {"available": False, "model": None}
    try:
        from app.ai.gemini_provider import check_gemini_status
        gemini_status = check_gemini_status()
    except Exception:
        pass

    any_ai = (has_key and quota_ok) or gemini_status["available"] or bool(ft_model)

    return {
        "ai_available": any_ai,
        "has_key": has_key,
        "quota_ok": quota_ok,
        "model": model if has_key else None,
        "fine_tuned_model": ft_model,
        "using_finetuned": bool(ft_model),
        "gemini_available": gemini_status["available"],
        "gemini_model": gemini_status.get("model"),
        "active_provider": (
            "fine-tuned" if ft_model else
            "openai" if (has_key and quota_ok) else
            "gemini" if gemini_status["available"] else
            "rules"
        ),
        "error": error_msg,
    }

# ─── Project API ───────────────────────────────────────────────────────────

@app.get("/api/projects")
def api_list_projects():
    return [p.model_dump() for p in list_projects()]

@app.post("/api/projects")
def api_create_project(req: CreateProjectRequest):
    p = Project(name=req.name)
    save_project(p)
    return p.model_dump()

@app.get("/api/projects/{pid}")
def api_get_project(pid: str):
    p = load_project(pid)
    if not p: raise HTTPException(404, "Not found")
    return p.model_dump()

@app.delete("/api/projects/{pid}")
def api_delete_project(pid: str):
    if not delete_project(pid): raise HTTPException(404, "Not found")
    return {"status": "deleted"}

@app.post("/api/projects/{pid}/shapes")
def api_add_shape(pid: str, req: AddShapeRequest):
    entry = ShapeEntry(prompt=req.prompt, description=req.description, dsl=req.dsl, image_base64=req.image_base64)
    p = add_shape_to_project(pid, entry)
    if not p: raise HTTPException(404, "Not found")
    return p.model_dump()

@app.delete("/api/projects/{pid}/shapes/{sid}")
def api_remove_shape(pid: str, sid: str):
    p = remove_shape_from_project(pid, sid)
    if not p: raise HTTPException(404, "Not found")
    return p.model_dump()

@app.post("/api/projects/{pid}/generate")
def api_generate_into_project(pid: str, request: PromptRequest):
    try:
        dsl_json = interpret_prompt(request.prompt, use_ai=request.use_ai)
        script = validate_dsl(dsl_json)
        shape_result = execute_dsl(script)
        img_bytes = render_shape(shape_result)
        img_b64 = base64.b64encode(img_bytes).decode()
        entry = ShapeEntry(prompt=request.prompt, description=shape_result.description,
                           dsl=script.model_dump(), image_base64=img_b64)
        p = add_shape_to_project(pid, entry)
        if not p: raise HTTPException(404, "Not found")
        mesh_data = generate_threejs_mesh(shape_result)
        return {"status": "success", "project": p.model_dump(), "shape": entry.model_dump(), "mesh": mesh_data}
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, detail=f"{type(e).__name__}: {e}")


# ─── Fine-Tuning & Dataset API ─────────────────────────────────────────────

class DatasetRequest(BaseModel):
    count: int = 1200
    seed: int = 42

class FineTuneRequest(BaseModel):
    count: int = 1200
    suffix: str = "shapex-cad"
    n_epochs: Optional[int] = None
    seed: int = 42


@app.post("/api/dataset/generate")
def api_generate_dataset(req: DatasetRequest):
    """Generate JSONL training dataset (local, no OpenAI call)."""
    try:
        from app.ai.dataset_generator import generate_dataset, generate_validation_set
        data_dir = os.path.join(os.path.dirname(__file__), "training_data")
        os.makedirs(data_dir, exist_ok=True)
        train_path = os.path.join(data_dir, "cad_train.jsonl")
        val_path = os.path.join(data_dir, "cad_val.jsonl")
        train_stats = generate_dataset(train_path, count=req.count, seed=req.seed)
        val_stats = generate_validation_set(val_path, count=max(50, req.count // 10), seed=req.seed + 57)
        return {"status": "success", "training": train_stats, "validation": val_stats}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, detail=f"{type(e).__name__}: {e}")


@app.get("/api/dataset/preview")
def api_preview_dataset(count: int = 5, category: Optional[str] = None):
    """Preview a few generated training samples with full metadata."""
    try:
        from app.ai.dataset_generator import PluginRegistry
        registry = PluginRegistry()
        samples = []
        for _ in range(count):
            if category:
                try:
                    samples.append(registry.generate_by_category(category))
                except ValueError:
                    samples.append(registry.generate_one())
            else:
                samples.append(registry.generate_one())
        return {"samples": samples}
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/dataset/plugins")
def api_list_plugins():
    """List all registered generator plugins with categories and tags."""
    try:
        from app.ai.dataset_generator import PluginRegistry
        registry = PluginRegistry()
        plugins = registry.list_plugins()
        categories = {}
        for p in plugins:
            cat = p["category"]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(p["name"])
        return {
            "total_plugins": len(plugins),
            "categories": categories,
            "plugins": plugins,
        }
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.post("/api/finetune/start")
def api_start_finetune(req: FineTuneRequest):
    """Run full fine-tuning pipeline: generate data -> upload -> create job."""
    try:
        from app.ai.fine_tune import FineTuneManager
        mgr = FineTuneManager()
        result = mgr.run_full_pipeline(
            count=req.count, suffix=req.suffix,
            n_epochs=req.n_epochs, seed=req.seed,
        )
        return {"status": "started", **result}
    except EnvironmentError as e:
        raise HTTPException(400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, detail=f"{type(e).__name__}: {e}")


@app.get("/api/finetune/jobs/{job_id}")
def api_check_finetune(job_id: str):
    """Check status of a fine-tuning job."""
    try:
        from app.ai.fine_tune import FineTuneManager
        mgr = FineTuneManager()
        return mgr.check_job(job_id)
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/finetune/jobs/{job_id}/events")
def api_finetune_events(job_id: str, limit: int = 20):
    """Get training events/logs for a fine-tuning job."""
    try:
        from app.ai.fine_tune import FineTuneManager
        mgr = FineTuneManager()
        return {"events": mgr.list_events(job_id, limit=limit)}
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.post("/api/finetune/jobs/{job_id}/cancel")
def api_cancel_finetune(job_id: str):
    """Cancel a running fine-tuning job."""
    try:
        from app.ai.fine_tune import FineTuneManager
        mgr = FineTuneManager()
        return mgr.cancel_job(job_id)
    except Exception as e:
        raise HTTPException(500, detail=str(e))


@app.get("/api/finetune/history")
def api_finetune_history():
    """Get all fine-tuning job history and active model."""
    try:
        from app.ai.fine_tune import FineTuneManager
        mgr = FineTuneManager()
        return mgr.get_history()
    except EnvironmentError:
        return {"active_model": None, "jobs": [], "error": "No API key configured"}
    except Exception as e:
        raise HTTPException(500, detail=str(e))


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE 1 — LANDING (/)
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
def landing_page():
    return """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShapeX — AI CAD Engine</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0a1a;color:#c9d1d9;min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;overflow:hidden;position:relative}
.bg{position:fixed;inset:0;background:radial-gradient(ellipse at 30% 20%,rgba(58,123,213,0.08),transparent 60%),radial-gradient(ellipse at 70% 80%,rgba(0,210,255,0.06),transparent 60%);pointer-events:none}
.grid-bg{position:fixed;inset:0;background-image:linear-gradient(rgba(255,255,255,0.015) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,0.015) 1px,transparent 1px);background-size:60px 60px;pointer-events:none}
.content{position:relative;z-index:1;text-align:center;max-width:700px;padding:40px 24px}
.logo{font-size:5rem;margin-bottom:8px;filter:drop-shadow(0 0 40px rgba(0,210,255,0.3))}
h1{font-size:3.2rem;font-weight:800;background:linear-gradient(135deg,#00d2ff,#3a7bd5,#7b68ee);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:12px;letter-spacing:-1px}
.tagline{font-size:1.15rem;color:#5a6a8a;margin-bottom:36px;line-height:1.6}
.tagline strong{color:#8892b0}
.cta{display:inline-flex;align-items:center;gap:10px;padding:16px 40px;border:none;border-radius:12px;background:linear-gradient(135deg,#00d2ff,#3a7bd5);color:#fff;font-size:1.1rem;font-weight:700;cursor:pointer;text-decoration:none;transition:all .3s;box-shadow:0 4px 30px rgba(0,210,255,0.25)}
.cta:hover{transform:translateY(-2px);box-shadow:0 8px 40px rgba(0,210,255,0.4)}
.features{display:flex;gap:24px;margin-top:48px;flex-wrap:wrap;justify-content:center}
.feat{background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);border-radius:12px;padding:20px;width:190px;text-align:center;transition:border-color .3s}
.feat:hover{border-color:rgba(58,123,213,0.3)}
.feat .icon{font-size:1.8rem;margin-bottom:8px}
.feat h3{font-size:.85rem;color:#8892b0;margin-bottom:4px}
.feat p{font-size:.72rem;color:#444}
.version{position:fixed;bottom:16px;color:#222;font-size:.7rem}
</style></head><body>
<div class="bg"></div><div class="grid-bg"></div>
<div class="content">
    <div class="logo">⬡</div>
    <h1>ShapeX</h1>
    <p class="tagline">
        <strong>AI-Powered Parametric CAD Engine</strong><br>
        Describe any mechanical part in plain English — get production-grade 3D geometry instantly.<br>
        Shafts, flanges, gears, assemblies, brackets, and more.
    </p>
    <a href="/projects" class="cta">🚀 Open Projects</a>
    <div class="features">
        <div class="feat"><div class="icon">🤖</div><h3>AI + Rules</h3><p>GPT-powered with smart offline fallback</p></div>
        <div class="feat"><div class="icon">⚙️</div><h3>Mechanical</h3><p>Shafts, flanges, gears, bearings, pipes</p></div>
        <div class="feat"><div class="icon">📐</div><h3>Parametric</h3><p>Strict DSL schema prevents hallucination</p></div>
        <div class="feat"><div class="icon">📦</div><h3>Export</h3><p>STL + PNG export for manufacturing</p></div>
    </div>
</div>
<div class="version">ShapeX v3.0 · AI Parametric CAD</div>
</body></html>"""


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE 2 — PROJECTS (/projects)
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/projects", response_class=HTMLResponse)
def projects_page():
    return """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShapeX — Projects</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0a1a;color:#c9d1d9;min-height:100vh}
.topbar{background:#0f0f1e;border-bottom:1px solid #1a1a30;padding:12px 24px;display:flex;align-items:center;gap:16px}
.topbar .logo{font-size:1.2rem;font-weight:700;background:linear-gradient(90deg,#00d2ff,#3a7bd5);-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-decoration:none}
.topbar .sep{color:#1a1a30}
.topbar .title{color:#5a6a8a;font-size:.9rem}
.container{max-width:1000px;margin:40px auto;padding:0 20px}
.header-row{display:flex;justify-content:space-between;align-items:center;margin-bottom:28px}
.header-row h2{font-size:1.5rem;color:#c9d1d9;font-weight:700}
.btn{padding:10px 22px;border:none;border-radius:10px;font-size:.9rem;font-weight:600;cursor:pointer;transition:all .2s}
.btn:hover{transform:scale(1.03)}
.btn-primary{background:linear-gradient(135deg,#00d2ff,#3a7bd5);color:#fff;box-shadow:0 2px 20px rgba(0,210,255,0.15)}
.btn-sm{padding:5px 12px;font-size:.75rem;border-radius:6px}
.btn-ghost{background:transparent;border:1px solid #2a2a40;color:#5a6a8a}
.btn-ghost:hover{border-color:#3a7bd5;color:#7bb8ff}
.btn-danger{background:rgba(255,50,50,0.1);border:1px solid rgba(255,50,50,0.2);color:#f55}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:20px}
.card{background:#0f0f1e;border:1px solid #1a1a30;border-radius:14px;overflow:hidden;cursor:pointer;transition:all .25s}
.card:hover{border-color:#3a7bd5;transform:translateY(-3px);box-shadow:0 8px 30px rgba(0,0,0,0.3)}
.card-thumb{height:170px;background:#080812;display:flex;align-items:center;justify-content:center;overflow:hidden}
.card-thumb img{max-width:100%;max-height:100%;object-fit:contain}
.card-thumb .empty-icon{color:#1a1a30;font-size:3.5rem}
.card-body{padding:16px}
.card-body h3{font-size:.95rem;color:#e6edf3;margin-bottom:6px}
.card-body .meta{font-size:.75rem;color:#3a3a5a;margin-bottom:6px}
.card-body .count{font-size:.8rem;color:#3a7bd5;font-weight:600}
.card-foot{display:flex;gap:6px;margin-top:10px}
.empty-state{text-align:center;padding:100px 20px}
.empty-state .big-icon{font-size:4rem;color:#1a1a30;margin-bottom:12px}
.empty-state h3{color:#3a3a5a;font-size:1.1rem;margin-bottom:6px}
.empty-state p{color:#2a2a40;font-size:.85rem;margin-bottom:20px}
.modal-bg{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.7);z-index:100;align-items:center;justify-content:center}
.modal-bg.show{display:flex}
.modal{background:#0f0f1e;border:1px solid #1a1a30;border-radius:16px;padding:32px;width:420px;max-width:92%}
.modal h3{color:#e6edf3;margin-bottom:18px;font-size:1.1rem}
.modal input{width:100%;padding:12px 16px;border-radius:10px;border:1px solid #1a1a30;background:#080812;color:#fff;font-size:1rem;margin-bottom:18px}
.modal input:focus{outline:none;border-color:#3a7bd5}
.modal-actions{display:flex;gap:10px;justify-content:flex-end}
</style></head><body>
<div class="topbar">
    <a href="/" class="logo">⬡ ShapeX</a>
    <span class="sep">|</span>
    <span class="title">Projects</span>
</div>
<div class="container">
    <div class="header-row">
        <h2>My Projects</h2>
        <button class="btn btn-primary" onclick="showModal()">＋ New Project</button>
    </div>
    <div class="grid" id="grid"></div>
    <div class="empty-state" id="empty" style="display:none">
        <div class="big-icon">📁</div>
        <h3>No projects yet</h3>
        <p>Create your first project to start designing mechanical parts.</p>
        <button class="btn btn-primary" onclick="showModal()">＋ Create Project</button>
    </div>
</div>
<div class="modal-bg" id="modal">
    <div class="modal">
        <h3>New Project</h3>
        <input id="pname" placeholder="e.g. Motor Assembly, Gearbox v2..." autofocus>
        <div class="modal-actions">
            <button class="btn btn-ghost" onclick="hideModal()">Cancel</button>
            <button class="btn btn-primary" onclick="create()">Create & Open</button>
        </div>
    </div>
</div>
<script>
async function load(){
    const r=await fetch('/api/projects');const data=await r.json();
    const g=document.getElementById('grid'),e=document.getElementById('empty');
    if(!data.length){g.innerHTML='';e.style.display='block';return}
    e.style.display='none';
    g.innerHTML=data.map(p=>`
        <div class="card" onclick="location='/workspace/${p.id}'">
            <div class="card-thumb">${p.thumbnail?`<img src="data:image/png;base64,${p.thumbnail}">`:'<span class="empty-icon">⬡</span>'}</div>
            <div class="card-body">
                <h3>${p.name}</h3>
                <div class="meta">${new Date(p.updated_at).toLocaleDateString()} · ${new Date(p.updated_at).toLocaleTimeString()}</div>
                <div class="count">${p.shapes.length} shape(s)</div>
                <div class="card-foot">
                    <button class="btn btn-sm btn-primary" onclick="event.stopPropagation();location='/workspace/${p.id}'">Open</button>
                    <button class="btn btn-sm btn-danger" onclick="event.stopPropagation();del('${p.id}')">Delete</button>
                </div>
            </div>
        </div>`).join('');
}
function showModal(){document.getElementById('modal').classList.add('show');document.getElementById('pname').focus()}
function hideModal(){document.getElementById('modal').classList.remove('show')}
async function create(){
    const n=document.getElementById('pname').value.trim();if(!n)return;
    const r=await fetch('/api/projects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:n})});
    const p=await r.json();location='/workspace/'+p.id;
}
async function del(id){if(!confirm('Delete this project and all its shapes?'))return;await fetch('/api/projects/'+id,{method:'DELETE'});load()}
document.getElementById('pname').addEventListener('keydown',e=>{if(e.key==='Enter')create()});
load();
</script></body></html>"""


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE 3 — WORKSPACE (/workspace/{id})  — AutoCAD-like + Copilot panel
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/workspace/{project_id}", response_class=HTMLResponse)
def workspace_page(project_id: str):
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShapeX — Workspace</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{height:100%;overflow:hidden}}
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0a14;color:#c9d1d9;display:flex;flex-direction:column}}

/* ── Toolbar ── */
.tb{{background:#0c0c18;border-bottom:1px solid #1a1a2e;padding:6px 14px;display:flex;align-items:center;gap:10px;flex-shrink:0;z-index:20}}
.tb .logo{{font-weight:700;font-size:1rem;background:linear-gradient(90deg,#00d2ff,#3a7bd5);-webkit-background-clip:text;-webkit-text-fill-color:transparent;text-decoration:none}}
.tb .sep{{color:#1a1a2e;margin:0 2px}}
.tb .pname{{color:#4a5a7a;font-size:.85rem;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.tb .spacer{{flex:1}}
.tb a,.tb button{{color:#3a4a6a;font-size:.78rem;padding:5px 10px;border-radius:6px;text-decoration:none;border:1px solid #1a1a2e;background:transparent;cursor:pointer;transition:all .15s;display:inline-flex;align-items:center;gap:4px}}
.tb a:hover,.tb button:hover{{background:#12122a;color:#7bb8ff;border-color:#2a3a5a}}

/* ── Main layout ── */
.main{{display:flex;flex:1;overflow:hidden;position:relative}}

/* ── Left: shapes tree ── */
.tree{{width:220px;background:#0c0c18;border-right:1px solid #1a1a2e;display:flex;flex-direction:column;flex-shrink:0}}
.tree-head{{padding:10px 12px;border-bottom:1px solid #1a1a2e;font-size:.8rem;color:#3a4a6a;display:flex;justify-content:space-between;align-items:center}}
.tree-head b{{color:#5a6a8a}}
.tree-list{{flex:1;overflow-y:auto;padding:6px}}
.ti{{display:flex;align-items:center;gap:8px;padding:8px;border-radius:6px;cursor:pointer;border:1px solid transparent;margin-bottom:3px;transition:all .15s}}
.ti:hover{{background:#10102a;border-color:#1a1a2e}}
.ti.sel{{background:#0e1a2e;border-color:#2a4a7a}}
.ti img{{width:36px;height:36px;border-radius:4px;object-fit:contain;background:#080812;flex-shrink:0}}
.ti .nm{{flex:1;min-width:0}}
.ti .nm h4{{font-size:.78rem;color:#8892b0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.ti .nm p{{font-size:.65rem;color:#2a3a50;margin-top:1px}}
.ti .x{{opacity:0;background:none;border:none;color:#f44;cursor:pointer;font-size:.8rem;padding:2px 5px;transition:opacity .15s}}
.ti:hover .x{{opacity:.7}}
.ti .x:hover{{opacity:1}}

/* ── Center: viewport ── */
.vp{{flex:1;background:#080812;display:flex;flex-direction:column;position:relative}}
.vp-canvas{{flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative}}
.vp-canvas img{{max-width:96%;max-height:96%;object-fit:contain}}
.vp-grid{{position:absolute;inset:0;background-image:radial-gradient(circle,#0e0e1e 1px,transparent 1px);background-size:24px 24px;pointer-events:none;opacity:.4}}
.vp-ph{{color:#1a1a30;text-align:center;z-index:1}}
.vp-ph .icon{{font-size:4rem}}
.vp-ph p{{font-size:.85rem;margin-top:8px;color:#1e2030}}
.vp-bar{{background:#0a0a14;border-top:1px solid #1a1a2e;padding:5px 12px;font-size:.68rem;color:#2a3a4a;display:flex;gap:18px;flex-shrink:0}}

/* ── Right: properties ── */
.props{{width:240px;background:#0c0c18;border-left:1px solid #1a1a2e;display:flex;flex-direction:column;flex-shrink:0}}
.props-head{{padding:10px 12px;border-bottom:1px solid #1a1a2e;font-size:.82rem;font-weight:600;color:#4a5a7a}}
.props-body{{flex:1;overflow-y:auto;padding:10px 12px;font-size:.78rem}}
.pg{{margin-bottom:14px}}
.pg h4{{font-size:.7rem;color:#3a4a6a;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px}}
.pr{{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #0e0e1e}}
.pr .k{{color:#3a4a6a}}.pr .v{{color:#8892b0;font-family:'Cascadia Code',monospace;font-size:.72rem}}
.dsl-pre{{background:#06060e;border-radius:6px;padding:8px;font-family:'Cascadia Code',monospace;font-size:.68rem;color:#3a8a6a;max-height:180px;overflow-y:auto;white-space:pre-wrap;margin-top:6px}}

/* ── Copilot panel (resizable, collapsible) ── */
.copilot{{position:absolute;bottom:0;right:260px;left:220px;height:220px;min-height:48px;max-height:70vh;background:#0c0c1a;border-top:2px solid #1a1a2e;display:flex;flex-direction:column;z-index:15;transition:height .15s ease}}
.copilot.collapsed{{height:42px!important;min-height:42px}}
.copilot-drag{{height:6px;cursor:ns-resize;background:transparent;flex-shrink:0;display:flex;align-items:center;justify-content:center}}
.copilot-drag::after{{content:'';width:40px;height:3px;border-radius:2px;background:#2a2a3e}}
.copilot-head{{display:flex;align-items:center;padding:6px 14px;border-bottom:1px solid #1a1a2e;flex-shrink:0;gap:8px}}
.copilot-head .badge{{background:linear-gradient(90deg,#00d2ff,#3a7bd5);color:#fff;font-size:.65rem;font-weight:700;padding:2px 8px;border-radius:8px}}
.copilot-head .title{{font-size:.82rem;color:#5a6a8a;font-weight:600;flex:1}}
.copilot-head button{{background:none;border:none;color:#3a4a6a;cursor:pointer;font-size:.85rem;padding:3px 6px;border-radius:4px;transition:color .15s}}
.copilot-head button:hover{{color:#7bb8ff}}
.copilot-chat{{flex:1;overflow-y:auto;padding:10px 14px;display:flex;flex-direction:column;gap:8px}}
.copilot.collapsed .copilot-chat,.copilot.collapsed .copilot-input,.copilot.collapsed .copilot-drag{{display:none}}
.msg{{max-width:85%;padding:8px 12px;border-radius:10px;font-size:.82rem;line-height:1.4;word-break:break-word}}
.msg.user{{align-self:flex-end;background:#1a2a4a;color:#a8c8f0}}
.msg.bot{{align-self:flex-start;background:#0e1820;color:#8892b0}}
.msg.bot img{{max-width:100%;border-radius:6px;margin-top:6px;border:1px solid #1a1a2e}}
.msg.err{{align-self:flex-start;background:#200a0a;color:#f66;font-size:.78rem}}
.copilot-input{{display:flex;gap:8px;padding:8px 14px;border-top:1px solid #1a1a2e;flex-shrink:0}}
.copilot-input input{{flex:1;padding:9px 14px;border-radius:8px;border:1px solid #1a1a2e;background:#080812;color:#fff;font-size:.88rem}}
.copilot-input input:focus{{outline:none;border-color:#3a7bd5}}
.copilot-input button{{padding:9px 18px;border:none;border-radius:8px;background:linear-gradient(90deg,#00d2ff,#3a7bd5);color:#fff;font-weight:600;cursor:pointer;font-size:.85rem;transition:opacity .15s}}
.copilot-input button:disabled{{opacity:.3;cursor:not-allowed}}

/* ── examples strip inside copilot ── */
.examples-strip{{display:flex;gap:4px;flex-wrap:wrap;padding:4px 0}}
.ex-tag{{padding:3px 9px;border-radius:10px;font-size:.68rem;background:#0e1420;border:1px solid #1a2a3a;color:#4a7ab0;cursor:pointer;transition:all .15s;white-space:nowrap}}
.ex-tag:hover{{background:#1a2a3e;color:#7bb8ff}}
</style></head><body>

<!-- Three.js CDN via importmap -->
<script type="importmap">
{{"imports":{{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}}}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
window.THREE=THREE;window.OrbitControls=OrbitControls;window._threeReady=true;
if(window._onThreeReady)window._onThreeReady();
</script>

<!-- Toolbar -->
<div class="tb">
    <a href="/" class="logo">⬡ ShapeX</a><span class="sep">›</span>
    <a href="/projects" style="border:none;padding:0;color:#3a4a6a;font-size:.82rem">Projects</a><span class="sep">›</span>
    <span class="pname" id="pname">Loading…</span>
    <div class="spacer"></div>
    <button onclick="toggleWireframe()" id="wfbtn" title="Toggle wireframe">🔲 Wire</button>
    <button onclick="resetCamera()" title="Reset camera view">🎯 Reset</button>
    <button onclick="dlPNG()" title="Download PNG">🖼 PNG</button>
    <button onclick="dlSTL()" title="Export STL">📦 STL</button>
</div>

<!-- Main -->
<div class="main">
    <!-- Tree -->
    <div class="tree">
        <div class="tree-head"><b>Shapes</b><span id="cnt">0</span></div>
        <div class="tree-list" id="tree"></div>
    </div>

    <!-- 3D Viewport -->
    <div class="vp" id="vp-container">
        <canvas id="three-canvas" style="width:100%;height:100%;display:block"></canvas>
        <div class="vp-ph" id="ph" style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;pointer-events:none">
            <div><div class="icon">⬡</div><p>Generate a shape using the prompt below</p></div>
        </div>
        <div class="vp-bar">
            <span id="sb-type">Type: —</span>
            <span id="sb-dim">Dims: —</span>
            <span>Units: mm</span>
            <span style="margin-left:auto;color:#1e2e40">Drag: rotate · Right-drag: pan · Scroll: zoom</span>
        </div>
    </div>

    <!-- Properties -->
    <div class="props">
        <div class="props-head">📐 Properties</div>
        <div class="props-body" id="propsbody"><p style="color:#2a2a40;font-style:italic">Select a shape</p></div>
    </div>

    <!-- Copilot Panel -->
    <div class="copilot" id="copilot">
        <div class="copilot-drag" id="cop-drag"></div>
        <div class="copilot-head">
            <span class="badge">AI</span>
            <span class="title">ShapeX Copilot</span>
            <span id="ai-indicator" style="font-size:.65rem;padding:2px 8px;border-radius:8px;background:#1a1a2e;color:#3a4a6a;margin-left:auto" title="Checking AI...">⏳ checking…</span>
            <button onclick="toggleCopilot()" id="cop-toggle" title="Minimize / Maximize">—</button>
            <button onclick="maximizeCopilot()" title="Maximize">⬜</button>
        </div>
        <div class="copilot-chat" id="chat">
            <div class="msg bot">
                👋 Describe any mechanical or heavy equipment part and I'll render it in 3D. Supports Caterpillar-style parts: hydraulic cylinders, track rollers, bucket teeth, cutting edges, and more. Rotate with mouse!<br>
                <div class="examples-strip">
                    <span class="ex-tag" onclick="fillPrompt(this)">Cylinder 40mm dia 100mm</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Stepped shaft 50x100, 30x80</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Gear blank 100mm 24 teeth</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Flange OD 200 ID 80 6 bolts</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Pipe OD 50 ID 30 length 200</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Box 50x30x20</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Sphere radius 30</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Torus major 30 minor 10</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Washer OD 20 ID 10 thickness 2</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Plate 200x120 thick 15 with boss 60mm and 4 holes</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Hydraulic cylinder bore 150 rod 90 stroke 1200</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Track roller D6 dozer</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Bucket tooth 100mm base 200mm long</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Track link 200mm pitch</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Idler 600mm diameter</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Cutting edge 2000mm</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Engine block 6 cylinders</span>
                    <span class="ex-tag" onclick="fillPrompt(this)">Quick coupler plate</span>
                </div>
            </div>
        </div>
        <div class="copilot-input">
            <input id="prompt" placeholder="Describe a shape…" autocomplete="off">
            <button id="gbtn" onclick="generate()">Generate</button>
        </div>
    </div>
</div>

<script>
const PID='{project_id}';
let project=null,activeIdx=-1;
let showWireframe=false;

// ═══════════════ Three.js Setup ═══════════════
let scene,camera,renderer,controls,meshGroup=null;

function initThree(){{
    const canvas=document.getElementById('three-canvas');
    const container=document.getElementById('vp-container');

    scene=new THREE.Scene();
    scene.background=new THREE.Color(0x0a0a14);
    scene.fog=new THREE.FogExp2(0x0a0a14,0.0008);

    // Camera
    camera=new THREE.PerspectiveCamera(45,container.clientWidth/container.clientHeight,0.1,10000);
    camera.position.set(100,80,150);

    // Renderer
    renderer=new THREE.WebGLRenderer({{canvas,antialias:true,alpha:true,preserveDrawingBuffer:true}});
    renderer.setSize(container.clientWidth,container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
    renderer.shadowMap.enabled=true;
    renderer.shadowMap.type=THREE.PCFSoftShadowMap;
    renderer.toneMapping=THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure=1.1;

    // Controls
    controls=new window.OrbitControls(camera,renderer.domElement);
    controls.enableDamping=true;
    controls.dampingFactor=0.08;
    controls.screenSpacePanning=true;
    controls.minDistance=5;
    controls.maxDistance=5000;
    controls.maxPolarAngle=Math.PI;

    // ── Grid ──
    const grid=new THREE.GridHelper(600,60,0x1a2040,0x0c0c20);
    grid.material.opacity=0.4;
    grid.material.transparent=true;
    scene.add(grid);

    // ── Axes ──
    const axes=new THREE.AxesHelper(80);
    axes.setColors(new THREE.Color(0xff4444),new THREE.Color(0x44ff44),new THREE.Color(0x4488ff));
    scene.add(axes);

    // ── Lighting (5-point studio setup) ──
    // Hemisphere: sky blue above, warm ground below
    const hemi=new THREE.HemisphereLight(0x4488cc,0x443322,0.6);
    scene.add(hemi);

    // Key light (warm, strong, casts shadows)
    const key=new THREE.DirectionalLight(0xfff0e0,1.4);
    key.position.set(150,250,200);
    key.castShadow=true;
    key.shadow.mapSize.set(1024,1024);
    scene.add(key);

    // Fill light (cool, softer, opposite side)
    const fill=new THREE.DirectionalLight(0xc0d8ff,0.7);
    fill.position.set(-120,100,-80);
    scene.add(fill);

    // Rim light (behind, for edge definition)
    const rim=new THREE.DirectionalLight(0x88aaff,0.5);
    rim.position.set(-50,50,-200);
    scene.add(rim);

    // Ambient base
    const amb=new THREE.AmbientLight(0x202040,0.4);
    scene.add(amb);

    // Resize
    window.addEventListener('resize',()=>{{
        const w=container.clientWidth,h=container.clientHeight;
        camera.aspect=w/h;camera.updateProjectionMatrix();
        renderer.setSize(w,h);
    }});

    animate();
}}

function animate(){{
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene,camera);
}}

function loadMeshIntoScene(meshData){{
    // Remove old group
    if(meshGroup){{
        meshGroup.traverse(c=>{{
            if(c.isMesh){{c.geometry.dispose();if(Array.isArray(c.material))c.material.forEach(m=>m.dispose());else c.material.dispose()}}
            if(c.isLineSegments){{c.geometry.dispose();c.material.dispose()}}
        }});
        scene.remove(meshGroup);meshGroup=null;
    }}

    meshGroup=new THREE.Group();
    const comps=meshData.components||[];

    // If legacy format (single mesh), wrap it
    if(!comps.length && meshData.vertices){{
        comps.push({{name:'body',vertices:meshData.vertices,indices:meshData.indices,color:'#4a90d9'}});
    }}

    const globalBox=new THREE.Box3();

    comps.forEach((comp,ci)=>{{
        const geom=new THREE.BufferGeometry();
        const verts=new Float32Array(comp.vertices);
        geom.setAttribute('position',new THREE.BufferAttribute(verts,3));
        geom.setIndex(comp.indices);
        geom.computeVertexNormals();

        const color=new THREE.Color(comp.color||'#4a90d9');
        const isHole=comp.name&&(comp.name.includes('hole')||comp.name.includes('bore')||comp.name.includes('inner'));

        // Material: holes get a distinct look
        const mat=new THREE.MeshPhysicalMaterial({{
            color:color,
            metalness:isHole?0.1:0.35,
            roughness:isHole?0.8:0.45,
            clearcoat:isHole?0:0.15,
            clearcoatRoughness:0.4,
            side:THREE.DoubleSide,
            wireframe:showWireframe,
            transparent:true,
            opacity:isHole?0.7:0.92,
            flatShading:false,
        }});

        const mesh=new THREE.Mesh(geom,mat);
        mesh.castShadow=true;
        mesh.receiveShadow=true;
        mesh.userData.compName=comp.name||('part_'+ci);
        meshGroup.add(mesh);

        // Edge outlines for clear feature definition
        const edges=new THREE.EdgesGeometry(geom,25);
        const edgeMat=new THREE.LineBasicMaterial({{
            color:isHole?0xff6666:color.clone().multiplyScalar(0.4),
            transparent:true,
            opacity:isHole?0.6:0.35,
            linewidth:1,
        }});
        const lines=new THREE.LineSegments(edges,edgeMat);
        lines.userData.isEdge=true;
        meshGroup.add(lines);

        // Expand bounding box
        geom.computeBoundingBox();
        globalBox.union(geom.boundingBox);
    }});

    scene.add(meshGroup);

    // Auto-fit camera to all components
    if(!globalBox.isEmpty()){{
        const center=new THREE.Vector3();globalBox.getCenter(center);
        const size=new THREE.Vector3();globalBox.getSize(size);
        const maxDim=Math.max(size.x,size.y,size.z);
        const dist=maxDim*2.2;
        camera.position.set(center.x+dist*0.5,center.y+dist*0.45,center.z+dist*0.7);
        controls.target.copy(center);
        controls.update();
    }}

    document.getElementById('ph').style.display='none';
}}

function toggleWireframe(){{
    showWireframe=!showWireframe;
    if(meshGroup)meshGroup.traverse(c=>{{
        if(c.isMesh)c.material.wireframe=showWireframe;
        if(c.isLineSegments&&c.userData.isEdge)c.visible=!showWireframe;
    }});
    document.getElementById('wfbtn').style.color=showWireframe?'#00d2ff':'#3a4a6a';
}}

function resetCamera(){{
    if(!meshGroup)return;
    const box=new THREE.Box3().setFromObject(meshGroup);
    const center=new THREE.Vector3();box.getCenter(center);
    const size=new THREE.Vector3();box.getSize(size);
    const dist=Math.max(size.x,size.y,size.z)*2.2;
    camera.position.set(center.x+dist*0.5,center.y+dist*0.45,center.z+dist*0.7);
    controls.target.copy(center);controls.update();
}}

// ═══════════════ Project Logic ═══════════════
async function loadProject(){{
    const r=await fetch('/api/projects/'+PID);
    if(!r.ok){{alert('Project not found');location='/projects';return}}
    project=await r.json();
    document.getElementById('pname').textContent=project.name;
    document.title='ShapeX — '+project.name;
    renderTree();
    if(project.shapes.length) selectShape(project.shapes.length-1);
}}

function renderTree(){{
    const el=document.getElementById('tree');
    document.getElementById('cnt').textContent=project.shapes.length;
    if(!project.shapes.length){{el.innerHTML='<p style="color:#1e2030;font-size:.78rem;padding:14px;text-align:center">No shapes yet</p>';return}}
    el.innerHTML=project.shapes.map((s,i)=>`
        <div class="ti ${{i===activeIdx?'sel':''}}" onclick="selectShape(${{i}})">
            <img src="data:image/png;base64,${{s.image_base64}}">
            <div class="nm"><h4>${{s.description}}</h4><p>${{s.prompt.substring(0,30)}}${{s.prompt.length>30?'…':''}}</p></div>
            <button class="x" onclick="event.stopPropagation();delShape('${{s.id}}')" title="Delete">✕</button>
        </div>`).join('');
}}

async function selectShape(i){{
    activeIdx=i;const s=project.shapes[i];renderTree();
    const op=(s.dsl.operations||[])[0]||{{}};
    document.getElementById('sb-type').textContent='Type: '+(op.type||'—').replace('create_','').replace('sketch_','');
    document.getElementById('sb-dim').textContent='Dims: '+dimStr(op);
    renderProps(s);
    // Load 3D mesh by re-generating from prompt
    try{{
        const r=await fetch('/api/mesh',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{prompt:s.prompt}})}});
        if(r.ok){{const mesh=await r.json();loadMeshIntoScene(mesh)}}
    }}catch(e){{}}
}}

function dimStr(o){{const p=[];if(o.radius)p.push('R='+o.radius);if(o.height)p.push('H='+o.height);if(o.length)p.push('L='+o.length);if(o.width)p.push('W='+o.width);if(o.outer_diameter)p.push('OD='+o.outer_diameter);if(o.steps)p.push(o.steps.length+' steps');return p.join(', ')||'—'}}

function renderProps(s){{
    const op=(s.dsl.operations||[])[0]||{{}};
    let h='<div class="pg"><h4>Description</h4><p style="color:#6a7a9a">'+s.description+'</p></div>';
    h+='<div class="pg"><h4>Parameters</h4>';
    for(const[k,v] of Object.entries(op)){{if(k==='type')continue;h+='<div class="pr"><span class="k">'+k+'</span><span class="v">'+(typeof v==='object'?JSON.stringify(v):v)+'</span></div>'}}
    h+='</div><div class="pg"><h4>DSL</h4><div class="dsl-pre">'+JSON.stringify(s.dsl,null,2)+'</div></div>';
    document.getElementById('propsbody').innerHTML=h;
}}

// ── Generate ──
async function generate(){{
    const val=document.getElementById('prompt').value.trim();if(!val)return;
    const btn=document.getElementById('gbtn');btn.disabled=true;btn.textContent='⏳';
    addMsg(val,'user');document.getElementById('prompt').value='';
    try{{
        const r=await fetch('/api/projects/'+PID+'/generate',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{prompt:val}})}});
        const d=await r.json();
        if(!r.ok){{addMsg('❌ '+(d.detail||'Error'),'err');return}}
        project=d.project;renderTree();activeIdx=project.shapes.length-1;renderTree();
        // Load 3D mesh directly from response
        if(d.mesh)loadMeshIntoScene(d.mesh);
        const op=(d.shape.dsl?.operations||[])[0]||{{}};
        document.getElementById('sb-type').textContent='Type: '+(op.type||'—').replace('create_','').replace('sketch_','');
        document.getElementById('sb-dim').textContent='Dims: '+dimStr(op);
        renderProps(d.shape);
        addMsg('✅ '+d.shape.description,'bot');
    }}catch(e){{addMsg('❌ '+e.message,'err')}}
    finally{{btn.disabled=false;btn.textContent='Generate'}}
}}

function addMsg(html,cls){{
    const c=document.getElementById('chat');
    const d=document.createElement('div');d.className='msg '+cls;d.innerHTML=html;c.appendChild(d);c.scrollTop=c.scrollHeight;
}}
function fillPrompt(el){{document.getElementById('prompt').value=el.textContent;document.getElementById('prompt').focus()}}

// ── Delete ──
async function delShape(sid){{
    if(!confirm('Delete?'))return;
    const r=await fetch('/api/projects/'+PID+'/shapes/'+sid,{{method:'DELETE'}});
    project=await r.json();
    if(activeIdx>=project.shapes.length)activeIdx=project.shapes.length-1;
    renderTree();
    if(project.shapes.length)selectShape(Math.max(0,activeIdx));
    else{{
        document.getElementById('ph').style.display='';
        if(meshGroup){{meshGroup.traverse(c=>{{if(c.isMesh){{c.geometry.dispose();c.material.dispose()}}if(c.isLineSegments){{c.geometry.dispose();c.material.dispose()}}}});scene.remove(meshGroup);meshGroup=null}}
        document.getElementById('propsbody').innerHTML='<p style="color:#2a2a40;font-style:italic">Select a shape</p>';
    }}
}}

// ── Export ──
function dlPNG(){{
    if(!renderer)return;
    renderer.render(scene,camera);
    const a=document.createElement('a');a.href=renderer.domElement.toDataURL('image/png');a.download='shape_3d.png';a.click();
}}
async function dlSTL(){{
    if(activeIdx<0||!project.shapes.length)return;const s=project.shapes[activeIdx];
    try{{const r=await fetch('/generate/stl',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{prompt:s.prompt}})}});if(!r.ok)return;const b=await r.blob();const u=URL.createObjectURL(b);const a=document.createElement('a');a.href=u;a.download='shape.stl';a.click();URL.revokeObjectURL(u)}}catch(e){{}}
}}

// ── Copilot collapse/maximize ──
let copCollapsed=false,copMaximized=false;
function toggleCopilot(){{
    const c=document.getElementById('copilot');
    copCollapsed=!copCollapsed;copMaximized=false;
    c.classList.toggle('collapsed',copCollapsed);
    c.style.height=copCollapsed?'':'220px';
    document.getElementById('cop-toggle').textContent=copCollapsed?'▲':'—';
}}
function maximizeCopilot(){{
    const c=document.getElementById('copilot');
    if(copCollapsed){{copCollapsed=false;c.classList.remove('collapsed');document.getElementById('cop-toggle').textContent='—'}}
    copMaximized=!copMaximized;
    c.style.height=copMaximized?'70vh':'220px';
}}

// ── Copilot resize drag ──
(function(){{
    const drag=document.getElementById('cop-drag'),cop=document.getElementById('copilot');
    let startY,startH;
    drag.addEventListener('mousedown',e=>{{startY=e.clientY;startH=cop.offsetHeight;document.addEventListener('mousemove',onMove);document.addEventListener('mouseup',onUp)}});
    function onMove(e){{const h=startH-(e.clientY-startY);cop.style.height=Math.max(48,Math.min(window.innerHeight*0.7,h))+'px';copCollapsed=false;cop.classList.remove('collapsed');document.getElementById('cop-toggle').textContent='—'}}
    function onUp(){{document.removeEventListener('mousemove',onMove);document.removeEventListener('mouseup',onUp)}}
}})();

document.getElementById('prompt').addEventListener('keydown',e=>{{if(e.key==='Enter')generate()}});

// Init — wait for Three.js module to load
function startApp(){{initThree();loadProject();checkAIStatus()}}
if(window._threeReady)startApp();
else window._onThreeReady=startApp;

async function checkAIStatus(){{
    try{{
        const r=await fetch('/ai-status');
        const d=await r.json();
        const el=document.getElementById('ai-indicator');
        if(d.ai_available){{
            const provider=d.active_provider||'rules';
            if(provider==='fine-tuned'){{
                const label='FT: '+d.fine_tuned_model.split(':').pop();
                el.textContent='🟣 '+label;
                el.style.background='#1a0a2a';el.style.color='#c084fc';
                el.title='Fine-tuned model: '+d.fine_tuned_model;
            }}else if(provider==='openai'){{
                el.textContent='🟢 '+d.model;
                el.style.background='#0a2a1a';el.style.color='#4ade80';
                el.title='OpenAI connected: '+d.model;
            }}else if(provider==='gemini'){{
                el.textContent='🔵 '+(d.gemini_model||'Gemini');
                el.style.background='#0a1a2a';el.style.color='#60a5fa';
                el.title='Google Gemini (free): '+(d.gemini_model||'gemini-2.5-flash');
            }}else{{
                el.textContent='🟡 Rules';
                el.style.background='#2a1a0a';el.style.color='#fbbf24';
                el.title='Using rule-based engine';
            }}
        }}else if(d.gemini_available){{
            el.textContent='🔵 '+(d.gemini_model||'Gemini');
            el.style.background='#0a1a2a';el.style.color='#60a5fa';
            el.title='Google Gemini (free): '+(d.gemini_model||'gemini-2.5-flash');
        }}else if(d.has_key && !d.quota_ok){{
            el.textContent='🔴 No quota';
            el.style.background='#2a0a0a';el.style.color='#f87171';
            el.title=(d.error||'Quota exhausted')+'. Using rule-based engine.';
        }}else{{
            el.textContent='🟡 Offline (rules)';
            el.style.background='#2a1a0a';el.style.color='#fbbf24';
            el.title='No API key. Using rule-based engine. Add GEMINI_API_KEY for free AI.';
        }}
    }}catch(e){{
        const el=document.getElementById('ai-indicator');
        el.textContent='⚪ Unknown';el.style.color='#555';
    }}
}}
</script></body></html>"""

