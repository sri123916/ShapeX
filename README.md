# ⬡ ShapeX — AI-Powered Parametric CAD Engine

> Describe any mechanical part in plain English — get production-grade 3D geometry instantly.

ShapeX converts natural language prompts into validated CAD geometry, rendered in a browser-based 3D workspace. It supports shafts, flanges, gears, assemblies, heavy equipment parts (Caterpillar-style), and more.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688)
![Three.js](https://img.shields.io/badge/Three.js-r160-black)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991)
![License](https://img.shields.io/badge/License-Private-red)

---

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Application](#running-the-application)
- [Usage](#usage)
- [API Reference](#api-reference)
- [AI System — Hybrid 3-Tier](#ai-system--hybrid-3-tier)
- [Supported CAD Operations](#supported-cad-operations)
- [Fine-Tuning Pipeline](#fine-tuning-pipeline)
- [Configuration](#configuration)
- [Screenshots](#screenshots)

---

## Features

- **Natural Language → 3D Geometry** — Type "Create a stepped shaft 50x100, 30x80" and get a rendered 3D model
- **AutoCAD-like Workspace** — Three.js 3D viewport with orbit controls, grid, axes, and studio lighting
- **Hybrid AI Engine** — Fine-tuned model → GPT-4o → Rule-based fallback (always works, even offline)
- **Strict DSL Validation** — Pydantic schema prevents AI hallucination; mechanical sanity checks catch impossible geometry
- **25+ Shape Types** — Cylinders, boxes, shafts, flanges, gears, pipes, assemblies, brackets, and more
- **Heavy Equipment Support** — Track rollers, hydraulic cylinders, bucket teeth, sprockets, cutting edges
- **STL & PNG Export** — Download 3D models as STL files for manufacturing, or PNG for documentation
- **Project Management** — Create, save, open, and delete projects with full shape history
- **Fine-Tuning Pipeline** — Plugin-based dataset generator (38 plugins, 6 constraint types) + OpenAI fine-tuning
- **Copilot-Style Chat** — Resizable prompt panel with example tags, minimize/maximize controls

---

## Tech Stack

| Category | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.10+ | Core application |
| **Web Framework** | FastAPI + Uvicorn | REST API + ASGI server |
| **AI / LLM** | OpenAI API (GPT-4o, GPT-4o-mini) | Natural language → CAD DSL interpretation |
| **3D Viewer** | Three.js r160 (CDN) | Browser-based 3D rendering with OrbitControls |
| **Server Rendering** | Matplotlib | 2D/3D server-side PNG generation |
| **Schema Validation** | Pydantic v2 | Strict DSL type checking & constraints |
| **Mesh & Export** | NumPy + numpy-stl | Mesh computation + binary STL export |
| **Configuration** | python-dotenv | `.env` file loading |
| **Data Storage** | JSON files | Project persistence + training data (JSONL) |

### Python Packages

```
fastapi              — Web framework / REST API
uvicorn[standard]    — ASGI server with hot reload
openai               — GPT API calls (interpretation + fine-tuning)
matplotlib           — Server-side 2D/3D shape rendering to PNG
pydantic             — DSL schema validation
numpy                — Mesh computation, STL geometry math
numpy-stl            — Binary STL file export
python-dotenv        — Load .env configuration
```

---

## Project Structure

```
Shapex/
├── main.py                        # FastAPI app + 3 HTML pages (landing, projects, workspace)
├── requirements.txt               # Python dependencies
├── .env                           # API keys, model config, server settings
├── .gitignore                     # Git ignore rules
├── README.md                      # This file
│
├── app/
│   ├── __init__.py
│   ├── projects.py                # JSON file-based project storage (CRUD)
│   │
│   ├── ai/
│   │   ├── __init__.py
│   │   ├── interpreter.py         # Hybrid AI interpreter (fine-tuned → GPT → rules)
│   │   ├── dataset_generator.py   # Plugin-based training data generator (38 plugins)
│   │   └── fine_tune.py           # OpenAI fine-tuning lifecycle manager
│   │
│   ├── dsl/
│   │   ├── __init__.py            # Pydantic DSL schema (25+ operation types)
│   │   └── validator.py           # JSON validation + mechanical sanity checks
│   │
│   └── geometry/
│       ├── __init__.py
│       └── shapes.py              # Geometry engine, renderers, STL/mesh/Three.js export
│
├── projects_data/                 # Saved project JSON files
└── training_data/                 # Generated JSONL datasets (for fine-tuning)
```

---

## Setup & Installation

### Prerequisites

- **Python 3.10+** — [Download](https://www.python.org/downloads/)
- **OpenAI API Key** (optional) — [Get one here](https://platform.openai.com/api-keys)
  - The app works **without an API key** using the rule-based engine
  - API key enables GPT-powered interpretation for complex prompts

### Install

```bash
# Clone or download the project
cd Shapex

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (CMD):
.venv\Scripts\activate.bat
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configure API Key (Optional)

Create or edit the `.env` file in the project root:

```env
# Required for AI-powered interpretation (optional — rules work without it)
OPENAI_API_KEY=sk-your-key-here

# AI Model (default: gpt-4o)
OPENAI_MODEL=gpt-4o

# Server
HOST=127.0.0.1
PORT=8080

# Windows encoding fix
PYTHONUTF8=1
```

---

## Running the Application

```bash
# Standard
python -m uvicorn main:app --reload --port 8080

# With UTF-8 (recommended on Windows)
python -X utf8 -m uvicorn main:app --reload --port 8080
```

Open your browser: **http://127.0.0.1:8080**

---

## Usage

### Workflow

1. **Landing Page** (`/`) — Read about ShapeX, click "Open Projects"
2. **Projects Page** (`/projects`) — Create a new project or open an existing one
3. **Workspace** (`/workspace/{id}`) — Type prompts in the Copilot chat panel to generate 3D shapes

### Example Prompts

| Prompt | What It Creates |
|---|---|
| `Cylinder 40mm dia 100mm` | Simple cylinder |
| `Box 50x30x20` | Rectangular block |
| `Stepped shaft 50x100, 30x80, 20x60` | 3-step turned shaft |
| `Flange OD 200 ID 80 6 bolts` | Bolted flange |
| `Gear blank 100mm 24 teeth` | Gear disc with bore |
| `Pipe OD 50 ID 30 length 200` | Hollow tube |
| `Plate 200x120 thick 15 with boss 60mm and 4 holes` | Assembly with features |
| `Hydraulic cylinder bore 150 rod 90 stroke 1200` | Heavy equipment part |
| `Track roller D6 dozer` | Caterpillar-style undercarriage part |
| `Bucket tooth 100mm base 200mm long` | Excavator wear part |

### Workspace Controls

| Control | Action |
|---|---|
| **Left-drag** | Rotate view |
| **Right-drag** | Pan view |
| **Scroll** | Zoom in/out |
| **🔲 Wire** | Toggle wireframe mode |
| **🎯 Reset** | Reset camera to default |
| **🖼 PNG** | Download current view as PNG |
| **📦 STL** | Export selected shape as STL |

---

## API Reference

### Shape Generation

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/generate` | Prompt → validated DSL → PNG (base64) |
| `POST` | `/generate/stl` | Prompt → STL file download |
| `POST` | `/execute-dsl` | Raw DSL JSON → shape |
| `POST` | `/validate` | Validate DSL only (no rendering) |
| `POST` | `/api/mesh` | Prompt → Three.js mesh data (vertices + indices) |

### Projects

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/projects` | List all projects |
| `POST` | `/api/projects` | Create new project |
| `GET` | `/api/projects/{id}` | Get project by ID |
| `DELETE` | `/api/projects/{id}` | Delete project |
| `POST` | `/api/projects/{id}/shapes` | Add shape to project |
| `DELETE` | `/api/projects/{id}/shapes/{sid}` | Remove shape |
| `POST` | `/api/projects/{id}/generate` | Generate shape into project |

### Fine-Tuning & Dataset

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/dataset/generate` | Generate JSONL training dataset |
| `GET` | `/api/dataset/preview` | Preview training samples |
| `GET` | `/api/dataset/plugins` | List all generator plugins |
| `POST` | `/api/finetune/start` | Full pipeline: generate → upload → train |
| `GET` | `/api/finetune/jobs/{id}` | Monitor fine-tuning job |
| `GET` | `/api/finetune/jobs/{id}/events` | Training events/logs |
| `POST` | `/api/finetune/jobs/{id}/cancel` | Cancel training job |
| `GET` | `/api/finetune/history` | Job history + active model |

### System

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/ai-status` | AI availability + fine-tuned model status |

---

## AI System — Hybrid 3-Tier

ShapeX uses a cascading AI architecture for maximum reliability:

```
┌─────────────────────────┐
│  1. Fine-Tuned Model    │  ← Fastest, cheapest, trained on your DSL
│     (if available)      │
└──────────┬──────────────┘
           │ fallback
┌──────────▼──────────────┐
│  2. Base GPT Model      │  ← Powerful general reasoning (gpt-4o)
│     (if API key set)    │
└──────────┬──────────────┘
           │ fallback
┌──────────▼──────────────┐
│  3. Rule-Based Engine   │  ← Always works, no API needed, 50+ keywords
│     (built-in)          │
└─────────────────────────┘
```

- **Auto-routing**: Simple prompts → rules (instant, free). Complex prompts → AI.
- **Retry + error correction**: If AI returns bad JSON, it auto-retries with the error as feedback.
- **Unicode sanitization**: Strips problematic characters (⌀, ±, ×) to prevent Windows encoding crashes.

---

## Supported CAD Operations

### 2D Sketches
`sketch_circle` · `sketch_rectangle` · `sketch_polygon` · `sketch_ellipse` · `sketch_triangle`

### 3D Primitives
`create_cylinder` · `create_box` · `create_sphere` · `create_cone` · `create_torus`

### Modifiers
`extrude` · `revolve` · `chamfer` · `fillet`

### Boolean Operations
`boolean_subtract` (cylinder/box/sphere tool)

### Mechanical Parts
`create_shaft` (stepped, with bore/fillet) · `create_flange` (with bolt pattern) · `create_gear_blank` (with hub)

### Assembly / Multi-Feature
`create_assembly` (base body + bosses + through-holes + blind holes + pads)

### Additional Parts
`create_pipe` · `create_l_bracket` · `create_washer` · `create_bearing_housing`

---

## Fine-Tuning Pipeline

ShapeX includes a production-grade fine-tuning system:

### Dataset Generator (Plugin-Based)

- **38 self-registering plugins** across 5 categories:
  - `basic` — cylinders, boxes, spheres, cones, torus
  - `mechanical` — shafts, flanges, gears, pipes, washers, brackets
  - `assembly` — mounting plates, counterbore plates, manifold blocks
  - `heavy_equipment` — track rollers, hydraulic cylinders, bucket teeth, sprockets
  - `multi_op` — sketch → extrude → fillet → boolean chains

- **6 constraint types** for constraint-aware training data:
  - `concentric` — inner feature within outer feature
  - `clearance_fit` — shaft-in-hole (H7/f6)
  - `interference_fit` — press fit
  - `bolt_circle_pattern` — evenly spaced holes on PCD
  - `coaxial` — shared axis
  - `symmetric_pair` — mirrored features

- **OpenCASCADE metadata** — every sample includes topology hints (`BRepPrimAPI_MakeCylinder`, face counts, boolean ops)

### How to Fine-Tune

```bash
# 1. Generate dataset (1200 samples, ~120KB)
# POST /api/dataset/generate  { "count": 1200 }

# 2. Start full pipeline (generate → upload → create fine-tune job)
# POST /api/finetune/start  { "count": 1200, "suffix": "shapex-cad" }

# 3. Monitor training
# GET /api/finetune/jobs/{job_id}

# 4. After training completes, the model ID is auto-saved to .env
# The hybrid interpreter will automatically use it
```

---

## Configuration

All configuration is in the `.env` file:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(none)* | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | Base model for AI interpretation |
| `OPENAI_FINETUNE_BASE` | `gpt-4o-mini` | Base model for fine-tuning |
| `OPENAI_FINETUNE_MODEL` | *(auto-set)* | Fine-tuned model ID |
| `HOST` | `127.0.0.1` | Server host |
| `PORT` | `8080` | Server port |
| `PYTHONUTF8` | `1` | Force UTF-8 encoding (Windows fix) |

---

## Screenshots

### Landing Page
> `GET /` — Dark-themed intro with feature highlights

### Projects Dashboard
> `GET /projects` — Create, open, delete projects

### 3D Workspace
> `GET /workspace/{id}` — AutoCAD-like environment with:
> - Three.js 3D viewport (rotate, pan, zoom)
> - Shapes tree panel (left)
> - Properties inspector (right)
> - Copilot chat with resizable panel (bottom)
> - Wireframe toggle, camera reset, PNG/STL export

---

## License

Private / Internal Use

---

*Built with Python, FastAPI, Three.js, OpenAI, and NumPy.*

