# Civora-AI: AI-Powered Civic Infrastructure Management Platform — Project Report

> This report documents the implemented architecture, domain model, machine learning pipeline, security controls, test verification, and deployment blueprint of **Civora-AI** (`c:\capstone\Civora-AI`).

---

## 1. Executive Summary

**Civora-AI** is an end-to-end, mobile-first civic infrastructure reporting and municipal triage platform. It bridges the gap between citizens and municipal/campus maintenance teams by transforming unstructured citizen photo submissions and GPS pins into deduplicated, authenticity-screened, dynamically prioritized, and auditable repair tasks.

The platform combines:
* A **Progressive Web App (PWA)** frontend built with HTML, Tailwind-styled CSS, Vanilla JavaScript, Leaflet/OpenStreetMap, and an offline-capable Service Worker.
* A **FastAPI Central Backend** managing authentication, image security validation, geospatial duplicate clustering, dynamic priority scoring, municipal analytics, and SQLite (WAL-mode) persistence.
* A **Local Multi-Model AI Pipeline** (deployable either in-process or as a separate FastAPI microservice) combining fine-tuned **YOLOv8 Nano** object detection, a **HuggingFace Vision Transformer (ViT)** synthetic-image authenticity screener fused with hardware camera EXIF inspection, and a rule-based **hazard severity scorer**.

---

## 2. Problem Statement & UN SDG Alignment

### Problem Statement
Municipalities and large campuses face persistent infrastructure issues—road potholes, uncollected garbage, and damaged streetlights—that directly affect safety and quality of life. Traditional reporting channels suffer from four operational bottlenecks:
1. **Unstructured & Duplicate Complaints:** Multiple citizens report the same physical defect separately, flooding queues and wasting dispatch effort.
2. **Manual Triage Bottlenecks:** Administrators must manually inspect photos, guess severity, and route tickets to the correct department.
3. **Lack of Verification & Trust:** Submissions may contain synthetic/AI-generated imagery, missing location accuracy, or unverified closures without repair proof.
4. **Zero Visibility for Citizens:** Reporters rarely receive structured updates or proof that an issue was actually resolved.

### Alignment with UN Sustainable Development Goals (SDGs)
* **SDG 11 — Sustainable Cities and Communities:** Improves road safety, public sanitation, and night-time street lighting while encouraging transparent citizen participation.
* **SDG 9 — Industry, Innovation, and Infrastructure:** Automates infrastructure defect localization, triage scoring, and geospatial maintenance analytics using computer vision.

---

## 3. Literature Review & Gap Analysis

### 3.1 Review of Existing Platforms & Research

* **Crowdsourced Civic Issue Reporting Platforms (FixMyStreet, SeeClickFix, Open311):** Platforms such as mySociety's *FixMyStreet* and CivicPlus's *SeeClickFix* (built around open standards like **Open311 GeoReport v2**) pioneered map-based citizen grievance reporting. Academic urban-informatics studies show that while these platforms increase civic participation, they rely predominantly on manual category selection by citizens and manual or basic proximity review by municipal operators—leading to high duplicate ticket volumes when many citizens report the same defect.
* **Deep Learning for Road & Infrastructure Defect Detection:** Real-time single-stage object detection introduced by **Redmon et al. (2016)** (*"You Only Look Once: Unified, Real-Time Object Detection"*, CVPR) enabled fast edge and server inference pipelines. **Arya, Maeda, Ghosh, Toshniwal, & Sekimoto (2022)** released **RDD2022**, a multi-national dataset of 47,400+ road images across six countries (including India and Japan), demonstrating that YOLO-family detectors effectively localize potholes and road surface cracks under real-world lighting. **Ultralytics YOLOv8 (Jocher et al., 2023)** further unified anchor-free detection efficiency with deployable PyTorch/ONNX inference.
* **Automated Waste & Streetlight Monitoring in Smart Cities:** In sanitation monitoring, **Kumar, Yadav, Gupta, & Ahn (2020)** (*"A Novel YOLOv3 Algorithm-Based Deep Learning Approach for Waste Segregation"*) and **Zailan, Mokhzaini, Hasikin, & Khairuddin (2022)** (*"An automated solid waste detection using the optimized YOLO model for riverine management"*) applied YOLO variants to detect solid waste and litter in complex outdoor scenes. Similarly, **Patil, Koluragi, & Ashokkumar (2023)** (*"Smart Garbage and Street Light Monitoring System for Smart City"*) combined garbage and streetlight monitoring, but relied on dedicated IoT hardware nodes—which require substantial municipal capital expenditure to deploy city-wide compared to smartphone crowdsourcing.
* **Vision Transformers & AI-Generated Media Forensics:** With the rise of generative AI, civic platforms risk receiving fabricated or manipulated incident photos. **Dosovitskiy et al. (2021)** (*"An Image is Worth 16x16 Words"*, ICLR) introduced the **Vision Transformer (ViT)**, while **Wang, Wang, Zhang, Owens, & Efros (2020)** (*"CNN-generated images are surprisingly easy to spot... for now"*, CVPR) and **Ojha, Li, & Lee (2023)** (*"Towards Universal Fake Image Detectors that Generalize Across Generative Models"*, CVPR) demonstrated that deep representations can detect synthetic imagery across unseen generators. However, standard civic-tech systems rarely integrate neural authenticity screening with hardware camera EXIF inspection.

### 3.2 Identified Research & Engineering Gaps

| Capability / Dimension | Traditional 311 (*FixMyStreet* / *SeeClickFix*) | Single-Domain YOLO Studies (*RDD2022* / Waste) | IoT Smart-City Frameworks (*Patil et al., 2023*) | **Civora-AI (Proposed System)** |
| :--- | :--- | :--- | :--- | :--- |
| **Multi-Hazard Vision Localization** | Manual citizen category selection | Single domain (roads only or waste only) | Sensor-based (no visual defect box) | Unified **3-class YOLOv8n** (`pothole`, `garbage`, `damaged_streetlight`) |
| **Hardware Deployment Cost** | Software/mobile (low cost) | Camera/dashcam datasets | High (dedicated IoT sensors per pole/bin) | **Zero custom hardware** (mobile-first PWA + browser GPS/camera) |
| **Synthetic Image Authenticity** | None | None | N/A | **ViT (`ai_vs_real_image_detection`) + EXIF fusion** across 4 calibrated tiers |
| **Spatial Duplicate Suppression** | Manual operator merging | Not addressed | Not addressed | **Automated 50m Haversine clustering** (`Report` -> `Issue`) |
| **Dynamic Urgency Triage** | Static queue / FIFO | Static severity or none | Threshold alerts | **Multi-factor priority** (AI severity + hazard risk + report count + aging) |
| **Audit & Closure Accountability** | Basic status notes | Offline evaluation only | Telemetry logs | **Immutable `issue_timeline`** + non-destructive override + repair proof photo |

---

## 4. System Architecture

Civora-AI follows a modular three-tier architecture designed around a clear separation between client presentation, operational state management, and AI inference.

```mermaid
flowchart TD
    Citizen["Citizen / Admin Browser (PWA + Leaflet Map)"] -->|"REST / JWT (HTTPS)"| Backend["FastAPI Central Backend (:8000)"]
    Backend -->|"SQLite WAL"| DB[("civora.db (Users, Issues, Reports, Timeline)")]
    Backend -->|"File Storage"| Uploads["uploads/ (reports & resolution proof)"]
    Backend -->|"50m Haversine"| Dup["Duplicate Clustering Engine"]
    Backend -->|"Multi-Factor Formula"| Prio["Dynamic Priority Engine"]
    Backend -->|"Reverse / Search Proxy"| OSM["OpenStreetMap Nominatim API"]
    Backend -->|"HTTP /predict (:8001) or In-Process Fallback"| AI["AI Vision Pipeline"]
    AI --> AuthScreen["Authenticity Screener (ViT + EXIF)"]
    AI --> YOLO["YOLOv8n Detector (models/improved_best.pt)"]
    AI --> Sev["Severity Scorer (25-100)"]
```

### Architectural Highlights
* **Dual-Mode AI Execution (`backend/app/ai_client.py`):** Checks a 128-entry SHA-256 in-memory cache first, attempts HTTP inference against the standalone AI microservice (`AI_SERVICE_URL`, default `http://127.0.0.1:8001` in `api/main.py`), and seamlessly falls back to in-process execution (`src/inference/predict.py`) on the raw image file so camera EXIF metadata is preserved.
* **Dynamic Frontend Discovery (`frontend/js/api.js`):** Automatically switches between same-origin relative paths (when served by FastAPI/Nginx) and configurable external backend URLs (`?backend=...`, `localStorage`, or EC2 wildcard DNS fallback) for split deployments such as Vercel or AWS Amplify.

---

## 5. Core Domain Model & Database Schema

A foundational design choice in Civora-AI is separating **Reports** (citizen submissions) from **Issues** (physical real-world problems).

```mermaid
erDiagram
    USERS ||--o{ REPORTS : submits
    ISSUES ||--o{ REPORTS : clusters
    ISSUES ||--o{ ISSUE_TIMELINE : logs

    USERS {
        TEXT id PK
        TEXT email UK
        TEXT password_hash
        TEXT full_name
        TEXT role
        TEXT phone
        INTEGER token_version
        TIMESTAMP created_at
    }

    ISSUES {
        TEXT id PK
        TEXT title
        TEXT category
        TEXT description
        REAL latitude
        REAL longitude
        TEXT address
        TEXT status
        INTEGER priority_score
        TEXT priority_level
        INTEGER report_count
        TEXT assigned_to
        TEXT assigned_department
        TEXT resolution_image_url
        TEXT resolution_notes
        TEXT admin_verified_category
        TIMESTAMP resolved_at
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    REPORTS {
        TEXT id PK
        TEXT issue_id FK
        TEXT user_id FK
        TEXT image_url
        REAL latitude
        REAL longitude
        TEXT address
        TEXT description
        TEXT citizen_category
        TEXT ai_category
        REAL ai_confidence
        TEXT ai_detections_json
        TEXT authenticity_status
        REAL authenticity_score
        INTEGER severity_score
        TEXT location_source
        REAL location_accuracy
        TEXT location_verification
        TEXT admin_verified_category
        TEXT admin_correction_reason
        TEXT admin_verified_by
        TIMESTAMP admin_verified_at
        TIMESTAMP created_at
    }

    ISSUE_TIMELINE {
        TEXT id PK
        TEXT issue_id FK
        TEXT from_status
        TEXT to_status
        TEXT action_notes
        TEXT actor_name
        TIMESTAMP created_at
    }
```

* **SQLite WAL Mode (`backend/app/database.py`):** Enables concurrent reads/writes with `PRAGMA foreign_keys = ON` and automatic backward-compatible schema migrations on startup.
* **Non-Destructive Admin Override:** When an administrator corrects a category via `PATCH /api/reports/{report_id}/admin-override`, the original `ai_category` and `citizen_category` remain untouched while `admin_verified_category`, `admin_correction_reason`, `admin_verified_by`, and `admin_verified_at` are recorded alongside an audit entry.

---

## 6. AI & Computer Vision Pipeline (`src/`)

### 6.1 Dataset & Preprocessing
* **Dataset (`datasets/civic_detection/data.yaml`):** 3 target civic infrastructure classes—`pothole`, `garbage`, and `damaged_streetlight`—split into:
  * **Train:** 2,087 images
  * **Validation:** 260 images
  * **Test:** 263 images
* **Preprocessing (`src/preprocessing/image.py`):** Normalizes EXIF orientation (`ImageOps.exif_transpose`), converts to RGB, resizes within `1280×1280` bounds with Lanczos resampling, and saves standardized JPEG inputs for the standalone microservice.

### 6.2 Object Detection (`src/inference/detect.py`)
* Uses **Ultralytics YOLOv8n** (`models/improved_best.pt`) with optional multi-model cascade support (`models/best.pt` using Test-Time Augmentation) fused via class-aware Non-Maximum Suppression (`iou_thresh=0.45`, `conf_threshold=0.20`).
* Computes instance-level metadata for every detected defect:
  * Bounding box (`[x1, y1, x2, y2]` and `bbox_dict`) clipped to EXIF-corrected image dimensions.
  * `area_ratio` and `relative_size` (`SMALL` `< 2%`, `MEDIUM` `2%–8%`, `LARGE` `>= 8%`).
  * `hazard_flag` (triggered when `area_ratio >= 0.08` or a `pothole` detection has `confidence >= 0.35`).
* **Honest Handling of Unknowns:** If no confident defect is found, the system returns `NO_CONFIDENT_DETECTION` with an empty list (never fabricating bounding boxes) and routes using the citizen-selected category.

### 6.3 Multi-Signal Authenticity Screening (`src/authenticity/screen.py`)
* Runs the local HuggingFace Vision Transformer (`dima806/ai_vs_real_image_detection`) on CPU and fuses the neural score with hardware camera EXIF metadata (`Make`, `Model`, `DateTimeOriginal`, `Software`).
* Classifies submissions into four calibrated operational states instead of hard-blocking citizens:
  * **`LIKELY_AUTHENTIC`**: `real_probability >= 0.70`, or genuine camera EXIF detected with `ai_generated_probability < 0.60`.
  * **`UNCERTAIN`**: `0.45 <= real_probability < 0.70`, or corrupt/missing files.
  * **`REVIEW_REQUIRED`**: `0.20 <= real_probability < 0.45`.
  * **`SUSPICIOUS`**: `real_probability < 0.20`.

### 6.4 Rule-Based Severity Scoring (`src/severity/scoring.py`)
* Evaluates physical hazard severity (`25–100`) using category base weights (`pothole: 65`, `waterlogging: 60`, `damaged_streetlight: 55`, `garbage: 45`, `other: 40`), scaled by `(0.65 + 0.35 * confidence)`, plus `+12` for large bounding boxes (`w > 80` and `h > 60`) and `+6` per additional defect (up to `+18`). Maps to `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`.

---

## 7. Operational Engines & Issue Lifecycle

### 7.1 Geospatial Duplicate Clustering (`backend/app/duplicate_engine.py`)
* Computes great-circle distance using the **Haversine formula** against all unresolved (`status != 'RESOLVED'`) issues of the matching category.
* Any new report within **`DUPLICATE_RADIUS_METERS` (default `50.0` m)** links to the nearest active issue, increments `report_count`, logs a corroboration entry in `issue_timeline`, and recomputes dynamic priority.

### 7.2 Dynamic Priority Engine (`backend/app/priority_engine.py`)
Computes an issue priority score clamped to **`[15, 100]`**:

$$\text{Priority Score} = \text{round}\big((0.55 \times \text{Severity}) + (0.35 \times \text{Category Risk}) + \text{Report Bump} + \text{Aging Bump}\big)$$

* **Category Risk Weights:** `pothole` (`50`), `waterlogging` (`45`), `damaged_streetlight` (`40`), `garbage` (`35`), `other` (`25`).
* **Report Bump:** $+6$ points per corroborating report beyond the first, capped at $+30$.
* **Aging Bump:** $+2$ points per 12 hours unresolved, capped at $+20$.
* **Priority Tiers:** `CRITICAL` ($\ge 75$), `HIGH` ($55\text{–}74$), `MEDIUM` ($35\text{–}54$), `LOW` ($< 35$).

### 7.3 Issue State Machine & Resolution Workflow

```mermaid
stateDiagram-v2
    [*] --> REPORTED: "Citizen submits report"
    REPORTED --> PENDING: "Admin triage"
    REPORTED --> ASSIGNED: "Dispatch staff/dept"
    PENDING --> ASSIGNED: "Dispatch staff/dept"
    ASSIGNED --> IN_PROGRESS: "Field repair started"
    IN_PROGRESS --> RESOLVED: "Resolution notes + optional proof photo"
    REPORTED --> RESOLVED: "Direct admin resolution"
    RESOLVED --> [*]
```

### 7.4 REST API Endpoints Summary

| Module | Endpoint | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| **Auth** | `POST /api/auth/register` | Public | Register new `CITIZEN` account |
| **Auth** | `POST /api/auth/login`, `GET /api/auth/me` | Public / Auth | JWT login and current user profile |
| **Reports** | `POST /api/reports/pre-scan` | Public (Rate-limited) | Ephemeral AI detection & authenticity preview |
| **Reports** | `POST /api/reports/submit` | Optional Auth | Validate, run AI, deduplicate, score, persist |
| **Reports** | `GET /api/reports/my`, `GET /api/reports` | Auth / Admin | Citizen tracking & admin submission feed |
| **Reports** | `GET /api/reports/{report_id}` | Optional Auth (IDOR-safe) | Full report, detections, siblings, timeline |
| **Reports** | `PATCH /api/reports/{report_id}/admin-override` | Admin | Non-destructive category verification |
| **Issues** | `GET /api/issues`, `GET /api/issues/map`, `GET /api/issues/{id}` | Public | Filtered issue queue, map pins, audit trail |
| **Issues** | `PATCH /api/issues/{id}/status`, `PATCH /api/issues/{id}/assign` | Admin | Lifecycle status and technician/dept dispatch |
| **Issues** | `POST /api/issues/{id}/resolve` | Admin | Close issue with remarks & proof image |
| **Analytics** | `GET /api/admin/analytics` | Admin | Operational KPIs & avg resolution hours |
| **Geo** | `GET /api/geo/reverse`, `GET /api/geo/search` | Public | Cached OpenStreetMap Nominatim proxy |
| **Health** | `GET /api/health` | Public | Platform health & version check |

---

## 8. Runtime Dynamics & Execution Lifecycle

This section details how Civora-AI behaves dynamically from server boot through live citizen reporting, AI inference, deduplication, and administrative resolution.

### 8.1 Server Startup & Model Pre-Warming (`backend/main.py`)
When the FastAPI application boots via `lifespan(app)`:
1. **Database Initialization & Migration:** `init_db()` creates missing tables (`users`, `issues`, `reports`, `issue_timeline`), enables `PRAGMA foreign_keys = ON` and SQLite `WAL` journal mode, and applies backward-compatible `ALTER TABLE` column migrations.
2. **Account Seeding:** `seed_initial_accounts()` checks if `users` is empty and inserts the default `ADMIN` (`admin@civora.org`) and `CITIZEN` (`citizen@civora.org`) accounts.
3. **Singleton Model Pre-Warming:** Calls `_get_model()` (`src/inference/detect.py`) and `_get_classifier()` (`src/authenticity/screen.py`) to load YOLOv8 and HuggingFace ViT weights into worker memory up front so the first HTTP request does not pay cold-load latency. If weights or ML libraries are missing, exceptions are logged as warnings and the server still starts cleanly in fallback mode.
4. **Static & Upload Mounts:** Ensures `uploads/reports` and `uploads/resolutions` exist, mounts `/uploads`, registers the 5 API routers, and mounts `frontend/` at `/` as the SPA root.

### 8.2 Client Boot & Service Worker Request Routing (`frontend/`)
1. **Initialization (`app.js`):** On `DOMContentLoaded`, `App.init()` initializes `Auth`, `Citizen`, and `Admin`, registers `/sw.js`, and runs `Api.checkHealth()` (`GET /api/health` with an `8s` `AbortController` timeout) to update the live status indicator (`OPS ACTIVE` / `API CONNECTED` vs. `API OFFLINE`).
2. **Dynamic Backend Resolution (`api.js`):** `Api.getBaseUrl()` uses same-origin relative URLs (`""`) on `localhost`, `127.0.0.1`, port `8000`, or `sslip.io`/`nip.io` hosts, and supports `?backend=` query overrides, `localStorage`, or EC2 HTTPS fallback when hosted separately (e.g. Vercel/Amplify).
3. **Offline Shell Caching (`sw.js`):** During service worker `install`, static assets (`/`, `/manifest.json`, `/css/styles.css`, and all 5 JS modules) are cached under `civora-v1`. At runtime, `GET` requests for static assets serve cache-first with network/root fallback, while all `/api/` and mutating requests (`POST`/`PATCH`) bypass the cache and go straight to the network.

### 8.3 End-to-End Runtime Sequence (Citizen Pre-Scan & Submission)

```mermaid
sequenceDiagram
    autonumber
    actor User as Citizen Browser (PWA)
    participant API as FastAPI Backend (:8000)
    participant Cache as In-Memory Caches
    participant AI as AI Microservice (:8001) / In-Process
    participant OSM as Nominatim OSM
    participant DB as SQLite WAL (civora.db)

    User->>API: GET /api/geo/reverse?lat=...&lon=... (debounced)
    API->>Cache: Check _REVERSE_CACHE (rounded ~11m key)
    alt Cache Miss
        API->>OSM: GET /reverse (4s timeout, custom User-Agent)
        OSM-->>API: Street / neighborhood / city JSON (or fallback)
        API->>Cache: Store in _REVERSE_CACHE (max 500)
    end
    API-->>User: Human-readable address

    User->>API: POST /api/reports/pre-scan (image)
    API->>API: Validate bytes + save temp file in uploads/staging/
    API->>AI: analyze_civic_image(staging_path)
    AI-->>API: Detections, Authenticity, Severity
    API->>API: Delete staging file in finally block
    API-->>User: Bounding boxes + suggested category (no DB write)

    User->>API: POST /api/reports/submit (image, GPS, category, notes)
    API->>API: Rate limit (20/min/IP) + validate image + save to uploads/reports/
    API->>Cache: Check SHA-256 in _INFERENCE_CACHE (max 128)
    alt Cache Miss
        API->>AI: POST http://127.0.0.1:8001/predict (10s timeout)
        alt Microservice Unavailable
            API->>AI: In-process predict(report_abs_path)
        end
        AI-->>API: YOLOv8 + ViT Authenticity + Severity
        API->>Cache: Store result by SHA-256 hash
    end
    API->>DB: Query unresolved issues (status != 'RESOLVED')
    API->>API: Haversine clustering (<= 50m) + calculate_dynamic_priority()
    alt Duplicate Match Found
        API->>DB: UPDATE issues (report_count++, priority) + INSERT timeline + INSERT report
    else New Physical Issue
        API->>DB: INSERT issue + INSERT timeline + INSERT report
    end
    API-->>User: report_id, issue_id, is_linked_to_existing_issue, AI diagnostics
```

### 8.4 Runtime Caching, Concurrency, Timeouts & Fallbacks

| Mechanism | Scope & Capacity | Runtime Behavior & Fallback |
| :--- | :--- | :--- |
| **Inference Cache** (`ai_client.py`) | In-memory FIFO/LRU dict (`128` entries), keyed by file **SHA-256** | Deduplicates repeated AI calls (e.g., pre-scan followed by submit on identical image bytes). |
| **AI Routing** (`ai_client.py`) | HTTP microservice (`10.0s` timeout) → In-process → Heuristic fallback | Preserves original camera EXIF by passing raw file path; returns `ERROR_FALLBACK` with Pillow dimensions and EXIF screening if inference raises. |
| **Model Singletons** (`detect.py`, `screen.py`) | Module-level globals (`_primary_model`, `_secondary_model`, `_CLASSIFIER`) | Loaded lazily once per worker (or at startup pre-warm); failed loads are cached as `False` to avoid retrying broken imports per request. |
| **Geocoding Cache** (`geo_routes.py`) | `_REVERSE_CACHE` (`500`, `~11m` precision) & `_SEARCH_CACHE` (`500`) | Upstream Nominatim calls use a `4.0s` timeout and degrade to coordinate strings (`Lat X, Lon Y`) or `[]` if unreachable. |
| **Rate Limiter** (`security_utils.py`) | `InMemoryRateLimiter` sliding window per `action:ip` | `10/min` register, `15/min` login, `40/min` pre-scan, `20/min` submit; returns HTTP `429` when exceeded. |
| **Database Concurrency** (`database.py`) | SQLite **WAL mode**, per-request `get_db()` context manager | Commits atomically on exit and rolls back on exception; `FOREIGN KEY` constraints enforced per connection. |
| **Admin Map & Triage Sync** (`app.js`, `admin.js`) | Tab/sub-view lifecycle | Triggers `map.invalidateSize()` on tab switches so Leaflet tiles render cleanly after hidden-to-visible DOM transitions. |

---

## 9. Security & Privacy Controls

Implemented in `backend/app/auth.py`, `backend/app/security_utils.py`, and `backend/scripts/admin_recovery.py`:
* **Password Hashing:** `PBKDF2-HMAC-SHA256` with 16-byte random salt and `100,000` iterations, verified via `hmac.compare_digest`.
* **Token Security & Session Revocation:** Custom `HS256` JWT tokens embed `token_version`; incrementing `token_version` via the admin recovery CLI immediately invalidates old tokens.
* **Privilege Escalation Prevention:** Public `POST /api/auth/register` strictly enforces `role = "CITIZEN"` regardless of request payload.
* **IDOR Redaction:** `GET /api/reports/{report_id}` redacts `user_id`, `reporter_name`, `reporter_email`, and `reporter_phone` unless the caller is the report owner or an `ADMIN`.
* **Strict Upload Validation:** Enforces a `10 MB` size cap, allowed extensions (`.jpg`, `.jpeg`, `.png`, `.webp`), magic-byte header verification, and `PIL.Image.verify()` decoding with a `10000×10000` dimension safety bound.
* **Rate Limiting & Defensive Headers:** In-memory sliding-window rate limiter on registration, login, pre-scan, and submission endpoints, plus `SecurityHeadersMiddleware` (`X-Content-Type-Options`, `X-Frame-Options`, `X-XSS-Protection`, `Referrer-Policy`, `Permissions-Policy`).

---

## 10. Model Training, Evaluation & Test Verification

### 10.1 YOLOv8n Training & Validation Metrics
Trained on `datasets/civic_detection/data.yaml` (2,087 train / 260 val images, 30 epochs, `imgsz=640`, `batch=16`) using an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`torch-2.11.0+cu128`, `ultralytics-8.4.220`), saving final weights to `models/improved_best.pt`:

| Run | Precision | Recall | mAP@50 | mAP@50-95 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline (`civora_yolo_v1-2`, epoch 30) | 0.788 | 0.694 | 0.759 | 0.601 | Historical baseline run |
| **Local GPU Run (`civora_yolo_local`)** | **0.868** | **0.760** | **0.817** | **0.613** | Best checkpoint (`models/improved_best.pt`) |

**Per-Class Validation Performance (`civora_yolo_local`):**

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pothole` | 139 | 337 | 0.919 | 0.742 | 0.842 | 0.682 |
| `garbage` | 62 | 140 | 0.742 | 0.593 | 0.655 | 0.505 |
| `damaged_streetlight` | 84 | 126 | 0.943 | 0.944 | 0.955 | 0.654 |

### 10.2 Automated Test Suite Results
Executed across all 14 test modules in `tests/` (`unittest discover -v -s tests -p "test_*.py"`):
* **Total Executed:** **72 tests** (`66` passed, `0` failures, `0` errors, `6` skipped in `41.21s`).
* **Coverage Areas:** Authentication (`test_auth.py`), security & IDOR/rate-limiting (`test_security.py`), admin recovery CLI (`test_admin_recovery.py`), duplicate clustering (`test_duplicate_engine.py`), priority scoring (`test_priority_engine.py`), AI vision & schema (`test_ai_pipeline.py`, `test_ai_pipeline_upgrade.py`), authenticity calibration (`test_authenticity.py`), geolocation & HTTPS configs (`test_geolocation_and_localization.py`, `test_geolocation_and_https.py`), analytics & report details (`test_report_detail.py`), frontend asset/API flows (`test_api.py`, `test_frontend_flows.py`), and full E2E lifecycle (`test_e2e_workflow.py`).
* *(The 6 skipped tests in `test_ai_pipeline_upgrade.py` guard optional external sample images from the original author's local filesystem.)*

---

## 11. Deployment Options

The repository includes ready-to-use deployment manifests across multiple targets:
* **Local / VS Code:** Single-command `backend/main.py` or `F5` debug configurations in `.vscode/launch.json`.
* **Container / PaaS:** `Dockerfile` (Python 3.11-slim with OpenCV system libs) and `render.yaml`.
* **Static Frontend + API Proxy:** `vercel.json` and `amplify.yml`.
* **Linux VPS / AWS EC2:** `deploy/civora.service` (systemd), `deploy/nginx_civora.conf` (TLS + reverse proxy for secure-context browser GPS), and `scripts/setup_https_ec2.sh`.

---

## 12. Known Limitations & Future Scope

1. **In-Memory State for Rate Limiting & Caching:** `InMemoryRateLimiter`, `_INFERENCE_CACHE`, and Nominatim geocoding caches live per-process. Scaling horizontally across multiple workers should migrate these to **Redis** and move from SQLite to **PostgreSQL + PostGIS** for spatial indexing.
2. **Duplicate Frontend Copy:** Both `frontend/` and `backend/frontend/` exist in the repository (`backend/main.py` mounts root `frontend/` first). Consolidating to a single frontend directory prevents drift.
3. **CORS & Production Secrets:** `backend/main.py` currently sets `allow_origins=["*"]` instead of reading `ALLOWED_ORIGINS` from `config.py`, and production deployments must override the default `SECRET_KEY`.
4. **Expanded Hazard Classes:** Adding `waterlogging` and additional municipal categories directly into the YOLOv8 training dataset (alongside `garbage` class augmentation to raise its `0.655` mAP@50) would reduce reliance on manual citizen triage.
5. **Notebook Credential Hygiene:** `notebooks/download_dataset.py` and `notebooks/download_streetlight.py` contain a hardcoded Roboflow API key for dataset downloads; this should be moved to an environment variable (`ROBOFLOW_API_KEY`) before public release.

---

## 13. References

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
2. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic Road Damage Detection*. arXiv / Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022).
3. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. Ultralytics.
4. Kumar, S., Yadav, D., Gupta, H., & Ahn, C. W. (2020). *A Novel YOLOv3 Algorithm-Based Deep Learning Approach for Waste Segregation: Towards Smart Waste Management*. Electronics.
5. Zailan, N. A., Mokhzaini, A., Hasikin, K., & Khairuddin, U. (2022). *An automated solid waste detection using the optimized YOLO model for riverine management*. Frontiers in Public Health.
6. Patil, S., Koluragi, V. V., & Ashokkumar, P. S. (2023). *Smart Garbage and Street Light Monitoring System for Smart City*.
7. Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. International Conference on Learning Representations (ICLR).
8. Wang, S.-Y., Wang, O., Zhang, R., Owens, A., & Efros, A. A. (2020). *CNN-generated images are surprisingly easy to spot... for now*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
9. Ojha, U., Li, Y., & Lee, Y. J. (2023). *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
10. mySociety (*FixMyStreet*) & Open311 (*GeoReport v2 Specification*) — Open civic issue reporting architectures.
