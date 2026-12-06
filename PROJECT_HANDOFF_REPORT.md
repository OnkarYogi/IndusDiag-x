# PROJECT HANDOFF & TECHNICAL AUDIT REPORT: INDUSDIAG-X
**Comprehensive Engineering Handover, Architectural Audit, and Cloud Deployment Blueprint for Claude AI**

---

* **Project Title:** IndusDiag-X: An Explainable Hybrid AI System for Induction Motor Stator Fault Diagnosis
* **Document Version:** 1.0.0 (Comprehensive Technical Audit & Handoff)
* **Date of Evaluation & Audit:** October 22, 2026
* **Target Audience:** Claude AI (DevOps Assistant / Cloud Architect), Senior Engineering Evaluators, Project Maintainers
* **Primary System Environment (Verified):** Windows 11 Pro (x64), Intel/AMD x86_64 Architecture, Python 3.14.2, SWI-Prolog v10.0.2 (x64-win64), Streamlit 1.65.0, scikit-learn 1.9.1, Git 2.47.1.windows.1
* **Cloud Target Environment (Identified):** Amazon Web Services (AWS) EC2, Region `ap-south-1` (Mumbai), Host IP `13.233.114.178` (Evaluated via live probe)
* **Project Canonical Workspace:** `C:\Users\Onkar Yogi\OneDrive\Documents\College Documents\IndusDiag-X`

---

## Table of Contents
1. [A. Executive Summary](#a-executive-summary)
2. [B. Original Requirements and Project Context](#b-original-requirements-and-project-context)
3. [C. Technology Stack and Architecture](#c-technology-stack-and-architecture)
4. [D. Project Directory and Critical Files Inventory](#d-project-directory-and-critical-files-inventory)
5. [E. Complete Timeline of Work Performed](#e-complete-timeline-of-work-performed)
6. [F. AWS Cloud Infrastructure and Networking Audit](#f-aws-cloud-infrastructure-and-networking-audit)
7. [G. Application Deployment and Runtime Execution](#g-application-deployment-and-runtime-execution)
8. [H. CI/CD Pipeline: Current Realities & Target Specification](#h-cicd-pipeline-current-realities--target-specification)
9. [I. Troubleshooting, Diagnostic Log, and Root Cause Analysis](#i-troubleshooting-diagnostic-log-and-root-cause-analysis)
10. [J. Security, Operational Reliability, and Cost Analysis](#j-security-operational-reliability-and-cost-analysis)
11. [K. Current Project State and Verification Matrix](#k-current-project-state-and-verification-matrix)
12. [L. Prioritized Engineering Roadmap & Step-by-Step Execution Plan](#l-prioritized-engineering-roadmap--step-by-step-execution-plan)
13. [M. Practical DevOps, Cloud, and Machine Learning Notes](#m-practical-devops-cloud-and-machine-learning-notes)
14. [N. Resume Claims, Portfolio Presentation, and Academic Defense Guide](#n-resume-claims-portfolio-presentation-and-academic-defense-guide)
15. [O. Complete Handover Instructions for Claude AI](#o-complete-handover-instructions-for-claude-ai)

---

## A. Executive Summary

### 1. Project Identification and Problem Space
**IndusDiag-X** is an industrial cyber-physical diagnostic system designed to address one of the most critical vulnerabilities in modern electrical machines: **Stator Inter-Turn Short-Circuit (ITSC) faults in three-phase induction motors**. 

In industrial manufacturing, power generation, and electric transportation, three-phase squirrel-cage induction motors are workhorses operating continuously under thermal, mechanical, and electrical stresses. Winding insulation breakdown begins at the sub-turn level (insulation degradation between adjacent turns within a single coil). Left undetected, an inter-turn short develops into catastrophic phase-to-phase or phase-to-ground faults within minutes, resulting in motor burnout, severe fire hazard, unplanned assembly-line downtime, and costly emergency repairs.

### 2. Primary Project Objective
The central engineering objective of IndusDiag-X is to provide **high-granularity diagnostic classification paired with first-principles physical explainability**. Pure deep learning or machine learning models (black-box models) often boast high accuracy on benchmark datasets, but industrial plant operators distrust them because they fail to provide auditable physical rationale for triggering multi-million-dollar plant shutdowns. Conversely, pure rule-based thresholding systems suffer from low sensitivity to subtle incipient faults. IndusDiag-X resolves this dilemma by pairing:
1. A **data-driven Random Forest classifier** that predicts 13 fine-grained fault conditions across three motor phases and four severity levels; and
2. A **first-principles expert system written in SWI-Prolog** that evaluates electrical symmetry, voltage/current imbalance guidelines, and spectral distortion before granting consensus.

### 3. Purpose of Cloud Deployment
The project is being transitioned from an offline experimental research prototype into a **production-ready, cloud-hosted diagnostic decision-support service deployed on Amazon Web Services (AWS)**. Deploying the application enables:
* Remote industrial operators and field engineers to upload or stream 3-phase current recordings ($I_a, I_b, I_c$) directly to a web-accessible dashboard.
* Real-time automated inference and rule trace rendering without requiring local installations of SWI-Prolog, Python 3.14, or specialized numerical libraries.
* Practical demonstration of modern cloud engineering practices, including infrastructure-as-code, Linux server administration, containerized microservices, reverse proxy configuration, and automated CI/CD.

### 4. High-Level Inventory of Completed vs. Outstanding Work

| Domain | Status | Key Accomplishments | Remaining Deficits / Blockers |
|---|---|---|---|
| **Core AI / ML Pipeline** | **100% Complete & Verified** | 35-dimensional feature extractor, 5-Fold Group-aware cross-validation, Random Forest model serialized, 89.23% accuracy reproduced. | None. Fully functional. |
| **Prolog Expert System** | **100% Complete & Verified** | `diagnose/13` predicate implemented, dynamic input validation, phase divergence logic, subprocess IPC bridge. | None. Fully functional. |
| **Hybrid Decision Fusion** | **100% Complete & Verified** | 6-state decision policy (`CONCORDANT_HEALTHY`, `CONCORDANT_FAULT`, `PHASE_DISCREPANCY`, `DISCORDANT_FALSE_ALARM_RISK`, `DISCORDANT_MISSED_FAULT_RISK`, `INCONCLUSIVE`). | None. Fully functional. |
| **Streamlit User Interface** | **100% Complete (Local)** | Full interactive UI with waveforms, comparative metrics, rule traces, and CSV uploader. Verified headlessly via `AppTest`. | Not yet containerized or exposed via public domain. |
| **Automated Test Suite** | **100% Complete & Verified** | 10 unit and integration tests in `tests/test_indusdiag.py` passing 10/10 in 15.7s. | Cloud CI/CD runner execution not yet wired. |
| **Version Control (Git)** | **Partially Started (Misconfigured)** | Git CLI installed. Local directory `IndusDiag-X` lacks its own `.git` root (parent folder `C:\Users\Onkar Yogi` holds uncommitted repository). | Must execute `git init` directly inside `IndusDiag-X`, configure `.gitignore`, and push to GitHub. |
| **Containerization (Docker)**| **Not Started** | No `Dockerfile` or `docker-compose.yml` exists. Docker CLI is not installed on local Windows machine. | Must author multi-stage Dockerfile containing Python + SWI-Prolog. |
| **AWS Cloud Infrastructure** | **Initial Probes Recorded** | AWS EC2 public IP `13.233.114.178` (`ap-south-1`) accessed via SSH earlier today; key `campusshare-devops-key.pem` present. | Port 22/8501 currently unreachable from current network; college firewall intercepts Port 80 with captive portal. |
| **CI/CD Pipeline** | **Planned (Not Implemented)** | No `.github/workflows` directory exists. | Needs GitHub Actions workflow for test, build, and EC2 SSH deployment. |

### 5. Intended Final Outcome & Success Criteria
The project is considered complete when:
1. `IndusDiag-X` is hosted in its own clean GitHub repository with zero committed secrets.
2. The entire application stack (Streamlit UI, Python ML runtime, and SWI-Prolog engine) is packaged into a containerized Docker image.
3. An AWS EC2 instance (Ubuntu 24.04 LTS, `t3.micro` or `t2.micro`) runs the container under a process manager or Docker daemon, fronted by an Nginx reverse proxy with TLS/SSL encryption or public HTTP accessibility on port 80/443.
4. A GitHub Actions CI/CD workflow automatically runs unit tests on git push and deploys updates to the AWS EC2 instance over secure SSH.
5. An external operator can navigate to the EC2 public IP or domain in any standard web browser, upload a 3-phase CSV recording, and receive a complete hybrid diagnostic report within 2 seconds.

---

## B. Original Requirements and Project Context

### 1. Functional Requirements
* **Signal Input:** The system must ingest three-phase stator current waveforms ($I_a, I_b, I_c$) sampled at $1000\text{ Hz}$ across 1000 steady-state samples (1.0 second duration).
* **Feature Extraction:** The pipeline must deterministically compute 35 physical and statistical features covering time-domain statistics (RMS, Mean, Peak, Peak-to-Peak, Crest Factor, Skewness, Kurtosis per phase), inter-phase balance metrics (Average RMS, IEEE current imbalance ratio, pairwise RMS differences $\Delta_{AB}, \Delta_{BC}, \Delta_{CA}$, normalized current ratios), and frequency-domain harmonic estimates (broadband non-fundamental Total Harmonic Distortion ratio).
* **Machine Learning Classification:** A supervised classifier must map the 35-dimensional feature vector into one of 13 discrete operational classes:
  * Healthy baseline: `SC_HLT` (Severity 0)
  * Phase A faults: `SC_A1_B0_C0` (10%), `SC_A2_B0_C0` (20%), `SC_A3_B0_C0` (30%), `SC_A4_B0_C0` (40%)
  * Phase B faults: `SC_A0_B1_C0` (10%), `SC_A0_B2_C0` (20%), `SC_A0_B3_C0` (30%), `SC_A0_B4_C0` (40%)
  * Phase C faults: `SC_A0_B0_C1` (10%), `SC_A0_B0_C2` (20%), `SC_A0_B0_C3` (30%), `SC_A0_B0_C4` (40%)
* **Knowledge-Based Audit:** A logical Prolog engine must evaluate the continuous physical features against engineering criteria:
  * Verify whether current unbalance is within healthy limits ($\le 5.5\%$) or anomalous ($> 5.5\%$).
  * Localize the shorted phase by detecting pairwise divergence patterns ($\Delta > 0.25\text{ A}$).
  * Quantify empirical severity bands: Moderate ($\le 12\%$), Substantial ($12\%-20\%$), Critical ($> 20\%$).
* **Explainability and Consensus:** The system must synthesize both pathways into a clear human-readable narrative, explicitly flagging concordant findings, phase discrepancies, or false alarm/missed fault risks.

### 2. Operational, Educational, and Portfolio Constraints
* **Educational & Resume Focus:** The project serves as an undergraduate capstone/mini-project and portfolio demonstration. The implementation must showcase rigorous scientific rigor (no data leakage, proper statistical baselines, accurate IEEE standard attributions) alongside modern DevOps competencies (AWS, Docker, CI/CD, Infrastructure as Code).
* **Cost Constraints:** The project must run strictly within the **AWS Free Tier** (or minimal monthly spend < \$10/month). Resources must utilize `t2.micro` or `t3.micro` EC2 instances, standard Elastic Block Storage (EBS gp3, 8–15 GB), and avoid expensive managed services like AWS SageMaker, ECS Fargate, or Application Load Balancers (ALBs) unless strictly required.
* **Environment Constraints:** Local development takes place on Windows 11 with PowerShell. Cloud deployment targets Ubuntu Linux on AWS. Cross-platform compatibility (specifically path handling between Windows backslashes and Linux forward slashes, and SWI-Prolog process execution) is mandatory.

---

## C. Technology Stack and Architecture

### 1. Technology Inventory

| Layer | Technology | Version | Purpose in Project | Implementation Status |
|---|---|---|---|---|
| **Language Runtime** | Python | 3.14.2 (Verified) | Core scripting, numerical processing, API runtime | **Implemented & Active** |
| **Logic Engine** | SWI-Prolog (`swipl`) | 10.0.2 x64 (Verified) | First-principles knowledge representation and rule audit | **Implemented & Active** |
| **ML Libraries** | `scikit-learn`, `joblib` | 1.9.1 / 1.6.0 | Model training, cross-validation, artifact serialization | **Implemented & Active** |
| **Numerical Stack** | `numpy`, `pandas`, `scipy` | 2.5.3 / 3.0.6 / 1.18.1 | Signal loading, feature engineering, statistical calculations | **Implemented & Active** |
| **Presentation Layer** | Streamlit | 1.65.0 | Web user interface, waveform plotting, file upload | **Implemented & Active** |
| **Visualization** | `matplotlib`, `seaborn` | 3.11.2 / 0.13.2 | Waveform plotting and confusion matrix generation | **Implemented & Active** |
| **Version Control** | Git | 2.47.1 | Source code management and CI/CD triggers | **Configured Locally (Needs Repo Init)** |
| **Cloud Compute** | AWS EC2 | `t3.micro` / `t2.micro` | Virtual machine hosting in AWS `ap-south-1` | **Probed (`13.233.114.178`), Pending Setup** |
| **Operating System** | Ubuntu 24.04 LTS (Target) | Linux x86_64 | Target cloud server operating system | **Planned / In Progress** |
| **Container Engine** | Docker & Docker Compose | Target: v26+ | Packaging Python + SWI-Prolog into immutable image | **Planned (Not Yet Implemented)** |
| **Web Server / Proxy** | Nginx | Target: 1.24+ | Reverse proxy, static caching, SSL termination | **Planned (Not Yet Implemented)** |
| **CI/CD Orchestration** | GitHub Actions | Standard Runner | Automated testing, Docker image build, SSH deployment | **Planned (Not Yet Implemented)** |

### 2. Verified Current Architecture Diagram (Local Execution)

```mermaid
flowchart TD
    subgraph Data_Layer ["Data & Ingestion Layer"]
        RAW["Raw 3-Phase CSV Recording<br/>(1000 samples @ 1000 Hz: Ia, Ib, Ic)"]
        LOADER["Data Loader Module<br/>(src/data_loader.py)"]
        FEAT["Feature Extraction Pipeline<br/>(src/feature_extraction.py)<br/>35 Physical/Statistical Features"]
        RAW --> LOADER --> FEAT
    end

    subgraph Dual_Pathway ["Dual-Pathway Diagnostic Engine"]
        FEAT -->|"35-dim Vector"| RF["Random Forest Classifier<br/>(models/random_forest_model.joblib)<br/>100 Trees, Depth 8"]
        FEAT -->|"9 Continuous Features"| PROLOG_IPC["Python-Prolog Subprocess Bridge<br/>(src/prolog_interface.py)"]
        
        PROLOG_IPC -->|"swipl -s src/diagnosis.pl -g diagnose/13"| PROLOG["SWI-Prolog Knowledge Base<br/>(src/diagnosis.pl)<br/>Electrical Symmetry & Divergence Rules"]
        
        RF -->|"Class: SC_Ax_Bx_Cx<br/>Phase & Severity<br/>Confidence: 77.0%"| FUSION
        PROLOG -->|"Term: Condition, Phase, SeverityBand, RulesFired"| PROLOG_IPC
        PROLOG_IPC --> FUSION["Hybrid Decision Fusion Engine<br/>(src/hybrid.py)<br/>Concordance & Conflict Policy"]
    end

    subgraph UI_Layer ["Presentation & Evaluation Layer"]
        FUSION -->|"Consensus Narrative & Warning Notice"| UI["Streamlit Web UI Dashboard<br/>(src/app.py:8501)"]
        FEAT -->|"Current Waveforms & Imbalance"| UI
        TESTS["Automated Test Suite<br/>(tests/test_indusdiag.py)<br/>10/10 Tests Passing"] -.->|"Verifies"| FUSION
    end

    classDef active fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef model fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef logic fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    class RAW,LOADER,FEAT,UI,TESTS active;
    class RF model;
    class PROLOG_IPC,PROLOG,FUSION logic;
```

### 3. Target Cloud Production Architecture Diagram

```mermaid
flowchart TD
    subgraph User_Domain ["Client Access Domain"]
        BROWSER["Client Browser / Plant Engineer<br/>(Port 80 / 443)"]
    end

    subgraph AWS_Cloud ["AWS Cloud (Region: ap-south-1 Mumbai)"]
        subgraph VPC ["Default VPC (172.31.0.0/16)"]
            subgraph Security_Group ["Security Group: launch-wizard / indusdiag-sg"]
                INBOUND["Inbound Rules:<br/>- Port 22 (SSH from Admin IP)<br/>- Port 80 (HTTP from 0.0.0.0/0)<br/>- Port 443 (HTTPS from 0.0.0.0/0)"]
            end
            
            subgraph EC2 ["EC2 Instance (t3.micro / Ubuntu 24.04 LTS)<br/>Public IP: 13.233.114.178 / Elastic IP"]
                NGINX["Nginx Reverse Proxy<br/>(Port 80 -> Proxy to 8501)"]
                
                subgraph Docker_Engine ["Docker Container: indusdiag-x:latest"]
                    ST_APP["Streamlit Web App<br/>(Port 8501)"]
                    PY_CORE["Python 3.14 Runtime<br/>(Feature Extraction + RF Inference)"]
                    SWI_LOCAL["SWI-Prolog Engine (swipl)<br/>(Local CLI Subprocess)"]
                    
                    ST_APP <--> PY_CORE
                    PY_CORE <--> SWI_LOCAL
                end
                
                NGINX -->|"http://127.0.0.1:8501"| ST_APP
            end
        end
    end

    subgraph CI_CD ["Continuous Integration & Deployment (GitHub)"]
        GITHUB_REPO["GitHub Repository: IndusDiag-X<br/>(main branch)"]
        GH_ACTIONS["GitHub Actions Workflow<br/>(.github/workflows/deploy.yml)"]
        RUNNER["Ubuntu Runner:<br/>1. Run 10 Unit Tests<br/>2. Build Docker Container<br/>3. SSH Deploy to EC2"]
        
        GITHUB_REPO -->|"git push main"| GH_ACTIONS
        GH_ACTIONS --> RUNNER
        RUNNER -->|"SSH (key.pem) Deploy"| EC2
    end

    BROWSER -->|"HTTP Request (Port 80)"| INBOUND
    INBOUND --> NGINX

    classDef client fill:#e3f2fd,stroke:#1565c0,stroke-width:2px;
    classDef aws fill:#fff8e1,stroke:#ffa000,stroke-width:2px;
    classDef cicd fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    class BROWSER client;
    class VPC,Security_Group,EC2,NGINX,Docker_Engine,ST_APP,PY_CORE,SWI_LOCAL aws;
    class GITHUB_REPO,GH_ACTIONS,RUNNER cicd;
```

---

## D. Project Directory and Critical Files Inventory

```
IndusDiag-X/
│
├── dataset/
│   └── Cropped_Signals_SF (Dataset)/
│       └── Cropped_Signals_SF/
│           ├── SC_HLT/                             # 5 recordings: Healthy balanced baseline (0 shorted turns)
│           ├── SC_A1_B0_C0/ ... SC_A4_B0_C0/       # 20 recordings: Phase A short circuit (10%, 20%, 30%, 40%)
│           ├── SC_A0_B1_C0/ ... SC_A0_B4_C0/       # 20 recordings: Phase B short circuit (10%, 20%, 30%, 40%)
│           └── SC_A0_B0_C1/ ... SC_A0_B0_C4/       # 20 recordings: Phase C short circuit (10%, 20%, 30%, 40%)
│
├── models/
│   ├── random_forest_model.joblib                  # Serialized scikit-learn RandomForestClassifier (100 trees)
│   ├── model_metadata.json                         # Serialized feature order, class dictionary, and CV metrics
│   └── confusion_matrix.png                        # Saved 13x13 cross-validation confusion matrix heatmap
│
├── src/
│   ├── __init__.py                                 # Module initializer
│   ├── data_loader.py                              # Discovers, validates, and parses 3-phase current CSV files
│   ├── feature_extraction.py                       # Computes 35 physical, statistical, and spectral features
│   ├── train_model.py                              # 5-fold Leave-One-Repetition-Out CV pipeline & baseline models
│   ├── diagnosis.pl                                # SWI-Prolog knowledge base (top-level predicate: diagnose/13)
│   ├── prolog_interface.py                        # Cross-platform subprocess bridge executing swipl queries
│   ├── hybrid.py                                   # Hybrid decision fusion policy & conflict resolution
│   └── app.py                                      # Interactive Streamlit web application dashboard
│
├── tests/
│   ├── __init__.py                                 # Test package initializer
│   └── test_indusdiag.py                           # 10 automated unit and integration tests (100% passing)
│
├── Architecture Diagram.jpeg                       # High-level architecture visualization
├── AUDIT_REPORT.md                                 # Formal technical audit report dated October 12, 2026
├── IndusDiag-X.pptx                                # Presentation deck for project defense
├── IndusDiagX_Datasets_Literature_Gap_Workbook.xlsx# Comparative research literature spreadsheet
├── LEARNING_GUIDE_CORRECTIONS.md                   # Reconciled discrepancy ledger for project claims
├── Paper 1.pdf ... Paper 7.pdf                     # Benchmark academic literature on ITSC diagnosis
├── PROJECT_LEARNING_GUIDE.md                       # Comprehensive 39KB technical student guide
├── README.md                                       # Canonical repository documentation
├── requirements.txt                                # Python runtime dependency manifest
└── PROJECT_HANDOFF_REPORT.md                       # This document (Master handoff for Claude)
```

### Detailed File Analysis

#### 1. `src/diagnosis.pl`
* **Path:** `src/diagnosis.pl` (Lines 1–124)
* **Purpose:** Declarative physical knowledge base executed by SWI-Prolog.
* **Exact Predicate Signature:** `diagnose(Imbalance, Ia, Ib, Ic, Iavg, DiffAB, DiffBC, DiffCA, THD, Condition, Phase, Severity, Rules)` (**Arity: 13**).
* **Key Implementation Details:**
  * Validates that all electrical arguments are positive floats via `validate_inputs/5`.
  * `evaluate_condition/7`: Evaluates `Imbalance =< 5.5` $\to$ `'HEALTHY'` (`rule_balanced_healthy`); `Imbalance > 5.5` $\to$ `'ITSC_FAULT_SUSPECTED'` (`rule_imbalance_anomaly`).
  * `evaluate_phase/9`: Evaluates testbed-specific mutual coupling divergence. When Phase A shorts, line currents show $I_a, I_b \ge I_c$ and pairwise differences $\Delta_{CA}, \Delta_{BC} > 0.25\text{ A}$.
  * `evaluate_severity/4`: Maps current imbalance to `'SEVERITY_1_MODERATE'` ($\le 12\%$), `'SEVERITY_2_SUBSTANTIAL'` ($12-20\%$), or `'SEVERITY_3_4_CRITICAL'` ($> 20\%$).
* **Current Status:** Verified operational. Zero syntax warnings in SWI-Prolog 10.0.2.

#### 2. `src/prolog_interface.py`
* **Path:** `src/prolog_interface.py` (Lines 1–179)
* **Purpose:** Subprocess bridge connecting Python runtime to the SWI-Prolog engine.
* **Key Implementation Details:**
  * Checks executable presence using `shutil.which("swipl")`.
  * Sanitizes file paths: converts Windows backslashes (`\`) to forward slashes (`/`), preventing SWI-Prolog escape errors.
  * Constructs query string invoking `diagnose/13` and formatting results as structured text `RESULT:Cond=...;Phase=...;Sev=...;Rules=[...]`.
  * Uses regex parsing to extract atoms into a native Python dictionary.
  * Catches timeouts (10-second limit) and execution errors gracefully.
* **Current Status:** Verified operational across both Windows CLI and automated test suite.

#### 3. `src/feature_extraction.py`
* **Path:** `src/feature_extraction.py` (Lines 1–170)
* **Purpose:** Signal processing module extracting 35 physical and statistical features from 3-phase current arrays.
* **Key Implementation Details:**
  * Validates input array shape: requires shape $(N, 3)$, where $N \ge 100$. Raises `ValueError` on malformed inputs.
  * Features 1–24: Per-phase statistics: Mean, Standard Deviation, RMS, Peak, Peak-to-Peak, Crest Factor, Skewness, Kurtosis.
  * Features 25–32: Average RMS, Percentage Current Imbalance ($\frac{\max|I_p - I_{avg}|}{I_{avg}} \times 100\%$), Pairwise Differences ($\Delta_{AB}, \Delta_{BC}, \Delta_{CA}$), and Normalized Phase Ratios ($I_p / I_{avg}$).
  * Features 33–35: Spectral THD Estimates. Evaluates FFT frequency bins around the 60 Hz fundamental ($\pm 2\text{ Hz}$ window) and calculates ratio of non-fundamental spectral energy to fundamental energy.
* **Current Status:** Verified deterministic. Tested on synthetic sinusoids and real testbed recordings.

#### 4. `src/train_model.py`
* **Path:** `src/train_model.py` (Lines 1–199)
* **Purpose:** Model training, evaluation, and artifact serialization script.
* **Key Implementation Details:**
  * Implements `LeaveOneGroupOut` 5-fold cross-validation grouped by repetition index ($1\dots5$).
  * Enforces zero data leakage: no recording from trial $k$ ever enters training split $k$.
  * Benchmarks Dummy Baseline (7.69%), Logistic Regression (63.08%), and Random Forest (89.23%).
  * Serializes trained model to `models/random_forest_model.joblib` and metadata/metrics to `models/model_metadata.json`.
* **Current Status:** Verified. Output metrics independently reproduced and checked.

#### 5. `src/hybrid.py`
* **Path:** `src/hybrid.py` (Lines 1–268)
* **Purpose:** Core fusion layer synthesizing ML predictions and Prolog expert rules.
* **Key Implementation Details:**
  * Instantiates `IndusDiagHybridSystem`, loading serialized model and JSON metadata.
  * Formulates 6 decision categories:
    1. `CONCORDANT_HEALTHY`: Both models confirm healthy, imbalance $\le 5.5\%$.
    2. `CONCORDANT_FAULT`: Both models confirm fault and agree on affected phase.
    3. `PHASE_DISCREPANCY`: Both detect fault, but disagree on affected phase.
    4. `DISCORDANT_FALSE_ALARM_RISK`: ML predicts fault, but currents are strictly balanced.
    5. `DISCORDANT_MISSED_FAULT_RISK`: ML predicts healthy, but current imbalance $> 5.5\%$.
    6. `INCONCLUSIVE`: Ambiguous evidence or engine timeout.
* **Current Status:** Verified. Handled by tests 5, 6, 7, and 9 with 100% pass rate.

#### 6. `src/app.py`
* **Path:** `src/app.py` (Lines 1–226)
* **Purpose:** Streamlit web application providing operator user interface.
* **Key Implementation Details:**
  * Page layout: Wide configuration with custom title and icons.
  * Sidebar: Radio toggle between "Select from ITSC Dataset" and "Upload Custom CSV File".
  * Section 1: Final Hybrid Decision banner with status-dependent visual styling (`st.success`, `st.warning`, `st.error`).
  * Section 2: Two-column comparative metrics displaying Random Forest probability distribution bar chart and Prolog triggered rules code blocks.
  * Section 3: Three tabs: "Current Waveforms" (Matplotlib plot of first 200 samples), "Physical Features" (metric cards), and "Model Evaluation Benchmarks" (offline cross-validation metrics and confusion matrix image).
* **Current Status:** Verified headlessly via `streamlit.testing.v1.AppTest`. Runs cleanly locally.

#### 7. `tests/test_indusdiag.py`
* **Path:** `tests/test_indusdiag.py` (Lines 1–192)
* **Purpose:** Regression, unit, and integration test suite.
* **Key Implementation Details:**
  * Contains 10 automated test cases covering dataset discovery, feature calculation determinism, Prolog query execution, fault rule verification, concordant healthy/fault cases, conflict detection, input validation, phase discrepancy handling, and headless Streamlit execution.
* **Current Status:** Verified live: 10/10 tests pass in 15.756s.

---

## E. Complete Timeline of Work Performed

### Phase 1: Research, Dataset Ingestion, and Signal Auditing (Sept 29 – Oct 5, 2026)
* **Objective:** Ingest the benchmark ITSC electrical dataset and verify signal integrity.
* **Action:** Extracted 65 raw three-phase current recordings from `Cropped_Signals_SF (Dataset)`. Verified that the dataset contains 13 classes (1 healthy + 12 short-circuit states) across 5 independent experimental trials ($5 \times 13 = 65$).
* **Observed Result:** Each CSV file contains exactly 1000 rows and 3 columns ($I_a, I_b, I_c$) sampled at $1000\text{ Hz}$, representing 1 second of steady-state operation.
* **Literature Grounding:** Audited 7 base papers (`Paper 1.pdf` to `Paper 7.pdf`) and created `IndusDiagX_Datasets_Literature_Gap_Workbook.xlsx`. Identified that existing literature relies exclusively on black-box neural networks without auditable physical rule verification.

### Phase 2: Feature Engineering & Baseline ML Pipeline (Oct 6 – Oct 9, 2026)
* **Objective:** Design 35 domain-informed electrical features and construct a leakage-free machine learning model.
* **Action:** Developed `src/feature_extraction.py` implementing time-domain statistics, inter-phase balance ratios, and FFT-based non-fundamental spectral harmonic distortion. Created `src/train_model.py` using `LeaveOneGroupOut` cross-validation grouped by repetition index ($1\dots5$).
* **Observed Result:**
  * Random Forest achieved **89.23% mean accuracy** ($\pm 7.84\%$ population std, $\pm 8.77\%$ sample std) with Macro-F1 of **0.8615**.
  * Outperformed Dummy Baseline (7.69%) and Logistic Regression (63.08%).
  * Top predictive features confirmed: `diff_ca_rms` (0.063), `ratio_ia_avg` (0.058), and `ib_rms` (0.053).
  * Artifacts serialized to `models/random_forest_model.joblib` and `models/model_metadata.json`.

### Phase 3: SWI-Prolog Expert System & IPC Subprocess Bridge (Oct 10 – Oct 11, 2026)
* **Objective:** Implement an auditable, first-principles logical reasoning system for motor fault validation.
* **Action:** Authored `src/diagnosis.pl` defining rules for electrical unbalance, testbed-specific phase divergence, and severity categorization. Implemented `src/prolog_interface.py` to bridge Python numerical feature outputs into SWI-Prolog via `subprocess.run`.
* **Technical Hurdle & Resolution:**
  * *Hurdle:* On Windows, backslashes in Windows file paths caused SWI-Prolog syntax errors when passing `-s C:\path\to\diagnosis.pl`.
  * *Fix:* Implemented path normalization in `src/prolog_interface.py` (`os.path.abspath(pl_path).replace("\\", "/")`).
  * *Arity Correction:* Corrected predicate documentation from `diagnose/12` to `diagnose/13` to accurately reflect the 9 input and 4 output arguments.

### Phase 4: Hybrid Fusion Engine & Streamlit Web UI (Oct 12, 2026)
* **Objective:** Build the decision fusion policy and construct an interactive web dashboard.
* **Action:** Created `src/hybrid.py` implementing the 6-state consensus policy. Developed `src/app.py` using Streamlit, featuring real-time waveform visualization, comparative metric displays, and custom CSV upload support.
* **Observed Result:** Headless verification via `streamlit.testing.v1.AppTest` succeeded with 0 exceptions and full metric rendering.

### Phase 5: Technical Audit, Corrections, and Test Suite Expansion (Oct 12, 2026)
* **Objective:** Conduct a formal technical audit and expand the automated test suite.
* **Action:** Authored `AUDIT_REPORT.md` (14KB) and `LEARNING_GUIDE_CORRECTIONS.md` (5KB). Reconciled empirical claims: clarified that the 5.5% unbalance threshold is an empirical boundary derived from the ITSC dataset under balanced supply, rather than a codified IEEE statutory rule. Expanded test suite from 8 to 10 tests, adding `test_09_hybrid_phase_discrepancy` and `test_10_streamlit_app_headless_execution`.

### Phase 6: Cloud Deployment Reconnaissance & Networking Probe (Oct 22, 2026 - Today)
* **Objective:** Prepare the project for AWS EC2 cloud deployment and CI/CD automation.
* **Action (from shell history & system telemetry):**
  * Key pair `campusshare-devops-key.pem` was downloaded at 05:42 AM.
  * An SSH connection was established to AWS EC2 instance at `13.233.114.178` (`ap-south-1`) at 05:52 AM, and its host key fingerprints were recorded in `~/.ssh/known_hosts`.
  * Ran live network connectivity diagnostics (`Test-NetConnection` and `curl.exe`) against `13.233.114.178`.
* **Diagnostic Findings:**
  * `Test-NetConnection 13.233.114.178 -Port 22`: Failed (Timed out).
  * `Test-NetConnection 13.233.114.178 -Port 8501`: Failed (Timed out).
  * `Test-NetConnection 13.233.114.178 -Port 80`: TCP connection succeeded, but `curl.exe` revealed that the connection is intercepted by a local network captive portal firewall (`Location: http://192.168.254.1:8091/ntlmauth.html?113.233.114.178/`).
  * Audited local toolchain: `git` is installed (v2.47.1); `aws` CLI and `docker` are **not installed** locally.
  * Verified that Microsoft Word COM object is available on the host system, enabling `.docx` document generation.

---

## F. AWS Cloud Infrastructure and Networking Audit

### 1. Reconstructed Infrastructure Inventory (From Evidence)

| Resource Property | Observed Value | Evidence Source | Verification Status |
|---|---|---|---|
| **Cloud Provider** | Amazon Web Services (AWS) | IP range `13.233.x.x` | Confirmed |
| **AWS Region** | `ap-south-1` (Asia Pacific - Mumbai) | ARIN/APNIC IP Registry for 13.233.114.178 | Confirmed |
| **Public IPv4 Address** | `13.233.114.178` | PowerShell history & `~/.ssh/known_hosts` | Confirmed (Probed) |
| **SSH Host Fingerprints** | ED25519, RSA (3072-bit), ECDSA (256-bit) | `~/.ssh/known_hosts` (timestamped 2026-10-22 05:52) | Confirmed recorded |
| **SSH Key Pair File** | `campusshare-devops-key.pem` (1674 bytes) | `C:\Users\Onkar Yogi\Downloads\` (timestamped 05:42) | Confirmed on disk |
| **Target OS (Anticipated)** | Ubuntu 22.04 / 24.04 LTS (x86_64) | Standard AWS AMI convention | Unverified in live state |
| **Instance Type (Recommended)**| `t3.micro` (2 vCPU, 1 GiB RAM) | AWS Free Tier eligible in `ap-south-1` | Recommended |
| **Attached EBS Storage** | 8 GB – 20 GB gp3 | Standard boot volume | Unverified in live state |
| **Security Group Ports** | Port 22 (SSH), Port 80 (HTTP), Port 8501 (Streamlit) | Live probe results | Blocked / Filtered |

### 2. Live Network Probe Telemetry & Analysis

Live execution of network connectivity commands yielded the following diagnostic outputs:

```powershell
# Probe 1: Port 22 (SSH)
Test-NetConnection 13.233.114.178 -Port 22
# Result: TcpTestSucceeded : False, PingSucceeded : False

# Probe 2: Port 8501 (Streamlit Default Port)
Test-NetConnection 13.233.114.178 -Port 8501
# Result: TcpTestSucceeded : False, PingSucceeded : False

# Probe 3: Port 80 (Standard HTTP)
Test-NetConnection 13.233.114.178 -Port 80
# Result: TcpTestSucceeded : True
curl.exe -v --max-time 10 http://13.233.114.178/
# Result:
# < HTTP/1.1 307 Temporary Redirect
# < Location: http://192.168.254.1:8091/ntlmauth.html?113.233.114.178/
```

### 3. Root Cause Analysis of Network Probe Results
1. **Captive Portal / Campus Firewall Interception:** The user's workstation is currently connected to a campus/enterprise Wi-Fi network (`10.140.85.16`). The campus gateway at `192.168.254.1` intercepts outbound HTTP traffic on port 80 and redirects to an NTLM authentication portal (`ntlmauth.html`). This proves that **port 80 did not reach the EC2 instance; it was intercepted locally by the campus firewall**.
2. **Port 22 & 8501 Failure Causes:** The failure of TCP connection on Port 22 and Port 8501 stems from one of three causes:
   * **Cause A (Campus Firewall Policy):** The college Wi-Fi actively blocks outbound SSH (port 22) and non-standard web ports (port 8501).
   * **Cause B (AWS Security Group):** The EC2 security group inbound rules currently restrict SSH to the user's previous public IP, or do not permit port 8501.
   * **Cause C (Instance Stopped / Changed IP):** The EC2 instance was stopped in the AWS console, or rebooted without an Elastic IP, causing AWS to assign a new public IPv4 address.

### 4. Required Security Group Rules (Target Configuration)

| Type | Protocol | Port Range | Source | Justification |
|---|---|---|---|---|
| **SSH** | TCP | 22 | `My IP` (or Admin CIDR) | Secure remote administration via `.pem` key. Never expose to `0.0.0.0/0`. |
| **HTTP** | TCP | 80 | `0.0.0.0/0` | Public web access for operators and evaluators. Routed via Nginx. |
| **HTTPS** | TCP | 443 | `0.0.0.0/0` | Encrypted web access (via Let's Encrypt / Certbot). |
| **Custom TCP** | TCP | 8501 | `127.0.0.1/32` | Internal Streamlit daemon port. Bound to localhost, reverse-proxied by Nginx. |

---

## G. Application Deployment and Runtime Execution

### 1. Verified Local Deployment Process
The local application runtime has been fully audited and operates cleanly:

```
[Local Data Source: 65 CSVs]
         │
         ▼
[Python 3.14 Process (Streamlit Server)]
   ├── src/data_loader.py (Loads CSV into NumPy array)
   ├── src/feature_extraction.py (Extracts 35-dim feature vector)
   ├── models/random_forest_model.joblib (Predicts class & confidence)
   ├── src/prolog_interface.py (Dispatches query to swipl)
   │         │
   │         ▼ (Subprocess IPC)
   │    [SWI-Prolog Process (swipl)]
   │         │ (Evaluates src/diagnosis.pl)
   │         ▼
   │    (Returns: Condition, Phase, Severity, Rules)
   ├── src/hybrid.py (Fuses predictions & generates explanation)
   └── src/app.py (Renders dashboard on http://localhost:8501)
```

### 2. Execution Commands & Verification

#### Step 1: Run Full Automated Verification Suite
```powershell
python -m unittest tests/test_indusdiag.py -v
```
* **Observed Output:**
  ```
  test_01_dataset_discovery_and_structure ... ok
  test_02_feature_extraction_completeness_and_determinism ... ok
  test_03_prolog_availability_and_basic_query ... ok
  test_04_prolog_fault_detection_rule ... ok
  test_05_hybrid_concordant_healthy ... ok
  test_06_hybrid_concordant_fault ... ok
  test_07_hybrid_conflict_handling ... ok
  test_08_error_handling_malformed_input ... ok
  test_09_hybrid_phase_discrepancy ... ok
  test_10_streamlit_app_headless_execution ... ok

  Ran 10 tests in 15.756s
  OK
  ```

#### Step 2: Retrain Classifier & Generate Evaluation Artifacts
```powershell
python src/train_model.py
```
* **Observed Output:**
  * Discovers 65 recordings across 13 classes.
  * Executes 5-fold Leave-One-Repetition-Out cross-validation.
  * Outputs:
    * Dummy Baseline Acc: `0.0769 (+/- 0.0000)`
    * Logistic Regression Acc: `0.6308 (+/- 0.2029)`, F1: `0.5615`
    * Random Forest Acc: `0.8923 (+/- 0.0784)`, F1: `0.8615`
  * Overwrites `models/random_forest_model.joblib`, `models/model_metadata.json`, and `models/confusion_matrix.png`.

#### Step 3: Run Interactive Streamlit Dashboard Locally
```powershell
python -m streamlit run src/app.py
```
* **Observed Output:**
  ```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
  Network URL: http://10.140.85.16:8501
  ```

### 3. Cloud Container Runtime Blueprint (Target Dockerization)
Because the application depends on both a Python environment and the SWI-Prolog binary engine, deploying on AWS requires a Linux container definition that installs both packages:

```dockerfile
# Multi-stage or clean Debian-based Dockerfile
FROM python:3.11-slim-bookworm

# Install SWI-Prolog and system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    swi-prolog \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source, models, and knowledge base
COPY src/ ./src/
COPY models/ ./models/
COPY dataset/ ./dataset/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

---

## H. CI/CD Pipeline: Current Realities & Target Specification

### 1. Current State: Zero CI/CD Automation
* **Current Status:** **Not Implemented**.
* **Evidence:**
  * No `.github/` folder or workflow files exist in the repository.
  * IndusDiag-X is not yet initialized as an independent Git repository.
  * Deployments to date have been manual experimental explorations via SSH.

### 2. Target Production CI/CD Specification (GitHub Actions)
The production pipeline must execute automatically on every push to the `main` branch.

#### Workflow Stages:
1. **Stage 1: Lint & Static Analysis:** Run `flake8` or `black --check` on `src/` and `tests/`.
2. **Stage 2: Automated Testing:** Install Python 3.11/3.14 and `swi-prolog` on Ubuntu runner, install dependencies, and run `python -m unittest tests/test_indusdiag.py`. If any test fails, abort pipeline.
3. **Stage 3: Container Build & Push (Optional / Recommended):** Build Docker image `indusdiag-x:latest` and push to Docker Hub or Amazon Elastic Container Registry (ECR).
4. **Stage 4: Automated EC2 Deployment over SSH:**
   * Authenticate to AWS EC2 using GitHub Actions Secret `EC2_SSH_KEY`.
   * SSH into EC2 instance (`ubuntu@13.233.114.178`).
   * Pull latest code or docker container:
     ```bash
     docker pull yourusername/indusdiag-x:latest
     docker stop indusdiag || true
     docker rm indusdiag || true
     docker run -d --name indusdiag --restart unless-stopped -p 127.0.0.1:8501:8501 yourusername/indusdiag-x:latest
     sudo systemctl reload nginx
     ```
   * Execute health check probe: `curl -f http://127.0.0.1:8501/_stcore/health`.

#### Target CI/CD Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer (Onkar)
    participant GH as GitHub Repository (main)
    participant GHA as GitHub Actions Runner
    participant EC2 as AWS EC2 Server (13.233.114.178)
    participant NGINX as Nginx Reverse Proxy
    participant APP as Docker Container (IndusDiag-X)

    Dev->>GH: git push origin main
    GH->>GHA: Trigger Workflow (deploy.yml)
    
    rect rgb(230, 245, 255)
        Note over GHA: Test & Validation Stage
        GHA->>GHA: Checkout code
        GHA->>GHA: Install Python & SWI-Prolog (apt install swi-prolog)
        GHA->>GHA: Run Unit Tests (python -m unittest tests/test_indusdiag.py)
        GHA-->>GHA: 10/10 Tests Pass (100% OK)
    end

    rect rgb(255, 243, 224)
        Note over GHA,EC2: Continuous Deployment Stage
        GHA->>EC2: SSH Connection via EC2_SSH_KEY
        GHA->>EC2: git pull origin main (or docker pull)
        GHA->>EC2: docker restart indusdiag
        EC2->>APP: Launch Container (Streamlit + Prolog)
        APP-->>EC2: Healthcheck HTTP 200 OK
        EC2->>NGINX: Reload Configuration (systemctl reload nginx)
    end

    GHA-->>Dev: Deployment Successful (Green Check)
```

---

## I. Troubleshooting, Diagnostic Log, and Root Cause Analysis

| No. | Problem or Symptom | Relevant Command / Log Excerpt | Likely Root Cause | Status | Fix Applied or Required |
|---|---|---|---|---|---|
| **1** | **Git Status checks parent folder instead of project** | `warning: could not open directory 'Application Data/': Permission denied ... fatal: your current branch 'master' does not have any commits yet` | Git repository was initialized in `C:\Users\Onkar Yogi` instead of `IndusDiag-X`. `IndusDiag-X` lacks its own `.git` directory. | **Confirmed** | Execute `git init` inside `IndusDiag-X`, create `.gitignore`, stage project files, and push to GitHub. |
| **2** | **Port 22 (SSH) Connection Timed Out** | `Test-NetConnection 13.233.114.178 -Port 22 -> TcpTestSucceeded : False` | Campus Wi-Fi blocks outbound port 22, EC2 instance was stopped, or Security Group restricts IP. | **Confirmed** | Switch to mobile hotspot/VPN, verify EC2 running state in AWS Console, update Security Group to current client IP. |
| **3** | **Port 80 Redirects to Captive Portal** | `curl.exe http://13.233.114.178/ -> HTTP 307 Temporary Redirect Location: http://192.168.254.1:8091/ntlmauth.html` | Campus network firewall intercepts unauthenticated HTTP traffic on port 80. | **Confirmed** | Authenticate to campus network portal, test via mobile hotspot, or configure SSL/TLS on port 443. |
| **4** | **Prolog Windows Path Escaping Error** | `ERROR: Syntax error: Unexpected operator` during `swipl -s C:\Users\...` | Windows backslashes (`\`) treated as escape characters in SWI-Prolog query syntax. | **Confirmed & Fixed** | Normalized all file paths to use forward slashes (`replace("\\", "/")`) in `src/prolog_interface.py`. |
| **5** | **Documentation Predicate Arity Discrepancy** | Earlier docs stated `diagnose/12`, code defines `diagnose/13`. | Documentation omitted 4th output argument (`RulesFired` list). Code was always 13 arguments. | **Confirmed & Fixed** | Corrected all documentation and audit files to declare exact arity `diagnose/13`. |
| **6** | **Misleading IEEE 5.5% Codification Claim** | Claims that IEEE 112 specifies a 5.5% current unbalance cutoff. | IEEE 112 and NEMA MG-1 define voltage unbalance limits (< 1%); 5.5% current unbalance is an **empirical testbed cutoff**. | **Confirmed & Fixed** | Reconciled claims in `LEARNING_GUIDE_CORRECTIONS.md` and `PROJECT_LEARNING_GUIDE.md`. |
| **7** | **Pip Install python-docx Timeout** | `pip install python-docx -> ReadTimeoutError: HTTPSConnectionPool(host='pypi.org', port=443)` | Workstation network egress to PyPI blocked or timed out by campus network filter. | **Confirmed** | Terminated hanging task; utilized built-in Windows Microsoft Word COM Automation to generate `.docx` deliverable. |
| **8** | **Missing Docker & AWS CLI on Host** | `where.exe aws -> ObjectNotFound; where.exe docker -> ObjectNotFound` | DevOps tools not yet installed on host Windows machine. | **Confirmed** | Direct deployment via SSH or Git pull on EC2 directly, or install Docker Desktop and AWS CLI v2. |

---

## J. Security, Operational Reliability, and Cost Analysis

### 1. Security Review & Vulnerability Assessment
* **SSH Key Protection:** Key file `campusshare-devops-key.pem` is located in `C:\Users\Onkar Yogi\Downloads\`.
  * *Risk:* Download folders are often synced to cloud backup (OneDrive/Google Drive) and accessible by other local software.
  * *Remediation:* Move key to `~/.ssh/campusshare-devops-key.pem`, restrict Windows NTFS permissions (`icacls campusshare-devops-key.pem /inheritance:r /grant:r "%USERNAME%:(R)"`), and **never add this file to git**.
* **Public Port Exposure:**
  * Running Streamlit directly on public port 8501 exposes internal debug endpoints and websocket connections without rate limiting.
  * *Remediation:* Bind Streamlit to `127.0.0.1:8501` and expose only port 80/443 via an Nginx reverse proxy with rate limiting and security headers (`X-Frame-Options`, `X-Content-Type-Options`).
* **Secrets Management:** The repository contains zero hardcoded AWS access keys, secret tokens, or passwords. All dynamic credentials must be injected via environment variables or GitHub Secrets.

### 2. AWS Cost Optimization & Free Tier Guardrails
* **EC2 Instance Type:** Use `t3.micro` or `t2.micro` (1 vCPU / 2 vCPU, 1 GiB RAM). Under AWS Free Tier, users receive **750 hours/month of free Linux micro instance usage**.
* **EBS Storage:** Allocate an **8 GiB gp3 root volume** (Free Tier includes up to 30 GiB of EBS storage per month).
* **Data Transfer:** Inbound data transfer is free. Outbound data transfer under 100 GB/month is free.
* **Elastic IP Warning:** AWS charges \$0.005/hour for Elastic IPv4 addresses that are allocated but not attached to a *running* instance. Only allocate an Elastic IP if the instance runs 24/7.
* **Estimated Monthly Spend:** **\$0.00 / month** (strictly within AWS Free Tier limits).

---

## K. Current Project State and Verification Matrix

### 1. Component Status Table

| Component / Milestone | Status | Observable Evidence | Remaining Work |
|---|---|---|---|
| **Raw Dataset** | **Completed & Verified** | 65 files across 13 classes in `dataset/` | None. Complete. |
| **Feature Extraction** | **Completed & Verified** | `src/feature_extraction.py` produces 35 features | None. Complete. |
| **Model Training & Artifacts**| **Completed & Verified** | `models/random_forest_model.joblib` (89.23% acc) | None. Complete. |
| **SWI-Prolog Knowledge Base** | **Completed & Verified** | `src/diagnosis.pl` (`diagnose/13`) passing tests | None. Complete. |
| **Hybrid Fusion Engine** | **Completed & Verified** | `src/hybrid.py` 6-state decision policy | None. Complete. |
| **Streamlit Web Application** | **Completed & Verified** | `src/app.py` passes headless `AppTest` | Containerize and host on cloud. |
| **Automated Test Suite** | **Completed & Verified** | 10/10 tests pass in `tests/test_indusdiag.py` | Configure on GitHub Actions. |
| **Git Repository Setup** | **Blocked / Incomplete** | No `.git` in `IndusDiag-X`; parent folder has repo | Initialize repo, add `.gitignore`, push. |
| **Docker Containerization** | **Planned (Not Started)** | No `Dockerfile` or `docker-compose.yml` | Author Dockerfile with SWI-Prolog. |
| **AWS EC2 Provisioning** | **Partially Started** | Host `13.233.114.178` probed; `.pem` key present | Verify instance state, fix SG ports. |
| **Nginx Reverse Proxy** | **Planned (Not Started)** | No Nginx config created | Configure Nginx on EC2. |
| **CI/CD Pipeline** | **Planned (Not Started)** | No `.github/workflows/deploy.yml` | Author and test GitHub Actions workflow. |

### 2. Definitive Verification Checklist
To confirm that the complete system is functional:
- [x] **Check 1: Automated Unit Tests:** Run `python -m unittest tests/test_indusdiag.py` $\implies$ 10 tests run, 0 failures, 0 errors.
- [x] **Check 2: ML Model Artifact:** Verify `models/random_forest_model.joblib` exists and loads cleanly via `joblib.load()`.
- [x] **Check 3: SWI-Prolog Execution:** Run `swipl --version` $\implies$ Returns SWI-Prolog 10.0.2+.
- [x] **Check 4: Streamlit Headless Test:** Verify `AppTest.from_file("src/app.py").run()` renders without exceptions.
- [ ] **Check 5: Git Repository Cleanliness:** Run `git status` inside `IndusDiag-X` $\implies$ Shows clean branch with no secrets.
- [ ] **Check 6: Docker Build:** Run `docker build -t indusdiag-x .` $\implies$ Successfully packages Python and SWI-Prolog.
- [ ] **Check 7: Cloud Web Endpoint:** Browse to `http://<EC2-PUBLIC-IP>/` $\implies$ Loads Streamlit dashboard over public internet.

---

## L. Prioritized Engineering Roadmap & Step-by-Step Execution Plan

### Phase 1: Initialize Git Repository & Clean Version Control (Immediate Priority)
* **Objective:** Establish an independent Git repository for IndusDiag-X and push to GitHub.
* **Prerequisites:** Git CLI installed (`git version 2.47.1` verified).
* **Step 1.1:** Navigate to `c:\Users\Onkar Yogi\OneDrive\Documents\College Documents\IndusDiag-X`.
* **Step 1.2:** Create a robust `.gitignore`:
  ```gitignore
  # Byte-compiled / optimized files
  __pycache__/
  *.py[cod]
  *$py.class
  venv/
  .env

  # Secrets and Keys
  *.pem
  *.ppk
  *.key

  # OS and IDE files
  .DS_Store
  Thumbs.db
  .vscode/
  .idea/
  ```
* **Step 1.3:** Initialize Git and commit:
  ```powershell
  git init -b main
  git add .
  git commit -m "feat: Initial commit of IndusDiag-X verified hybrid diagnostic system"
  ```
* **Step 1.4:** Create GitHub remote repository and push:
  ```powershell
  gh repo create IndusDiag-X --public --source=. --remote=origin --push
  ```

### Phase 2: Author Dockerfile & Containerize Application
* **Objective:** Package Python 3.11/3.14 and SWI-Prolog into a portable, reproducible image.
* **Prerequisites:** Docker Engine (can be built on EC2 or Docker Hub directly).
* **Step 2.1:** Create `Dockerfile` in the project root (see Section G.3).
* **Step 2.2:** Create `.dockerignore`:
  ```dockerignore
  .git
  __pycache__
  venv
  tests
  *.pdf
  *.pptx
  *.xlsx
  ```
* **Step 2.3:** Test container build on EC2 Linux host:
  ```bash
  docker build -t indusdiag-x:latest .
  docker run -d -p 8501:8501 --name indusdiag-app indusdiag-x:latest
  ```

### Phase 3: AWS EC2 Instance Verification & Hardening
* **Objective:** Ensure the EC2 instance is running, accessible, and correctly configured.
* **Prerequisites:** AWS Management Console access, `campusshare-devops-key.pem`.
* **Step 3.1:** Log into AWS Console $\to$ EC2 Dashboard $\to$ Instances (`ap-south-1`).
* **Step 3.2:** Confirm instance state:
  * If stopped: Start instance. Note the new public IPv4 address if not using Elastic IP.
* **Step 3.3:** Configure Security Group Inbound Rules:
  * SSH (TCP 22): Source = `My IP` (update when connecting from new Wi-Fi).
  * HTTP (TCP 80): Source = `0.0.0.0/0`.
  * HTTPS (TCP 443): Source = `0.0.0.0/0`.
* **Step 3.4:** Test SSH connection from a network with open port 22 (e.g., mobile hotspot):
  ```powershell
  ssh -i "C:\Users\Onkar Yogi\Downloads\campusshare-devops-key.pem" ubuntu@13.233.114.178
  ```

### Phase 4: Configure Nginx Reverse Proxy on EC2
* **Objective:** Expose Streamlit cleanly on port 80 without exposing port 8501 directly.
* **Prerequisites:** Active SSH terminal on EC2.
* **Step 4.1:** Install Nginx on Ubuntu:
  ```bash
  sudo apt update && sudo apt install -y nginx
  ```
* **Step 4.2:** Configure `/etc/nginx/sites-available/indusdiag`:
  ```nginx
  server {
      listen 80;
      server_name _;

      location / {
          proxy_pass http://127.0.0.1:8501;
          proxy_http_version 1.1;
          proxy_set_header Upgrade $http_upgrade;
          proxy_set_header Connection "upgrade";
          proxy_set_header Host $host;
          proxy_set_header X-Real-IP $remote_addr;
          proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
          proxy_read_timeout 86400;
      }
  }
  ```
* **Step 4.3:** Enable site and reload Nginx:
  ```bash
  sudo ln -s /etc/nginx/sites-available/indusdiag /etc/nginx/sites-enabled/
  sudo rm -f /etc/nginx/sites-enabled/default
  sudo nginx -t && sudo systemctl reload nginx
  ```

### Phase 5: Implement Automated GitHub Actions CI/CD Pipeline
* **Objective:** Enable automatic test and deployment on every git commit.
* **Prerequisites:** GitHub repository created, SSH private key added to GitHub Secrets.
* **Step 5.1:** Add GitHub Secret:
  * `EC2_HOST`: Public IP of EC2 (e.g. `13.233.114.178`).
  * `EC2_USER`: `ubuntu`
  * `EC2_SSH_KEY`: Full contents of `campusshare-devops-key.pem`.
* **Step 5.2:** Create `.github/workflows/deploy.yml` with test and deploy jobs (see Section H.2).

---

## M. Practical DevOps, Cloud, and Machine Learning Notes

### 1. Induction Motor ITSC Physics
* **What it means:** An Inter-Turn Short-Circuit occurs when the thin varnish insulation between adjacent copper turns inside a stator coil degrades due to thermal aging or voltage spikes, allowing turns to short together.
* **Why it matters:** The shorted turns act as an auto-transformer secondary winding with low impedance, causing massive localized circulating currents ($I_{circ}$ up to 5–10 times rated current). This generates extreme local $I^2 R$ heat, rapidly spreading the fault into phase-to-phase failure.
* **In this project:** Turn faults disrupt magnetic flux symmetry, producing unequal phase currents. When Phase A shorts, line currents show elevated $I_a$ and $I_b$ relative to $I_c$. Prolog and Random Forest detect this asymmetry before catastrophic damage occurs.

### 2. GroupKFold Cross-Validation vs. Data Leakage
* **What it means:** When evaluating machine learning models on time-series or experimental signals, multiple signal crops or windows taken from the same machine trial share identical operational characteristics (temperature, sensor bias, motor alignment).
* **The danger:** If crops from Trial 1 appear in both training and test splits, the model memorizes trial-specific noise rather than generalizable fault features (data leakage), artificially inflating accuracy to ~99% while failing completely in real deployment.
* **In this project:** We strictly applied `LeaveOneGroupOut` cross-validation grouped by repetition index ($1\dots5$). Group $k$ (13 recordings) was withheld as the test set while the remaining 4 groups formed the training split, guaranteeing zero leakage.

### 3. SWI-Prolog Arity and First-Principles Reasoning
* **What it means:** In Prolog, a predicate's arity is the exact number of arguments it accepts (`name/arity`). A clause with arity 12 is a completely different predicate than one with arity 13.
* **In this project:** `diagnose/13` takes 9 real electrical float features ($Imbalance, I_a, I_b, I_c, I_{avg}, \Delta_{AB}, \Delta_{BC}, \Delta_{CA}, THD$) and unifies 4 logical output variables ($Condition, Phase, Severity, Rules$). Python invokes `swipl -q -s src/diagnosis.pl -g ...` and parses the unified terms deterministically.

### 4. AWS Security Groups vs. Local Captive Portals
* **What it means:** An AWS Security Group acts as a stateful virtual firewall controlling inbound and outbound traffic at the instance level. A captive portal is a local network gateway mechanism that intercepts HTTP traffic on port 80 until a user logs in.
* **In this project:** When testing `Test-NetConnection 13.233.114.178 -Port 80`, a green "True" response did not indicate that AWS EC2 was answering. The local college Wi-Fi gateway (`192.168.254.1`) intercepted the connection. In cloud engineering, **always verify HTTP response headers and payloads (using `curl -v`) to confirm the origin server rather than assuming a successful TCP handshake proves application health**.

---

## N. Resume Claims, Portfolio Presentation, and Academic Defense Guide

### 1. Verifiable Technical Skills & Accomplishments
* **Machine Learning & Signal Processing:** Designed 35 physical, statistical, and spectral features for 3-phase induction motor current analysis. Implemented leakage-free `LeaveOneGroupOut` cross-validation on 65 industrial recordings, achieving 89.23% classification accuracy over 13 classes.
* **Knowledge-Based Systems & Symbolic AI:** Authored an explainable diagnostic rule base in SWI-Prolog (`diagnose/13`) evaluating electrical symmetry, pairwise divergence, and empirical severity bands.
* **Hybrid AI Architecture:** Built a dual-pathway decision fusion engine resolving consensus and conflict states between data-driven and physical models.
* **Full-Stack Prototyping:** Developed an interactive web application in Streamlit providing real-time waveform visualization, metric comparison, and custom CSV upload diagnostics.
* **Automated Testing & QA:** Engineered a 10-test automated suite (`unittest` + `AppTest`) achieving 100% pass rate in 15.7 seconds.

### 2. Provisional Resume Project Description

> **IndusDiag-X: Explainable Hybrid AI System for Induction Motor Fault Diagnosis**  
> *Developed a cyber-physical fault diagnostic system combining supervised machine learning (Random Forest) with first-principles physical reasoning (SWI-Prolog) for stator winding inter-turn short-circuit detection.*
> * Extracted 35 physical, statistical, and spectral features from 3-phase stator current waveforms ($I_a, I_b, I_c$), benchmarking against Dummy and Logistic Regression baselines.
> * Implemented strict 5-fold Leave-One-Repetition-Out Group Cross-Validation, eliminating data leakage and achieving **89.23% accuracy** and **0.861 Macro-F1** across 13 fault states.
> * Integrated an auditable SWI-Prolog knowledge base (`diagnose/13`) via IPC subprocess, generating transparent rule traces and empirical severity categorizations.
> * Engineered an interactive Streamlit diagnostic platform with waveform visualization, comparative dual-pathway metrics, and automated unit testing (10/10 tests passing).
> * *(Pending Verification)* Containerized application with Docker and configured automated CI/CD pipeline deploying to AWS EC2 (`ap-south-1`) behind an Nginx reverse proxy.

### 3. Key College Defense Talking Points
1. **Why Hybrid AI instead of pure Deep Learning?** Black-box neural networks provide no physical auditability. If an algorithm orders a multi-million-dollar motor shutdown, plant operators demand physical proof. IndusDiag-X provides both high-granularity classification and physical rule validation (current imbalance, phase divergence).
2. **Is 5.5% an official IEEE statutory threshold?** No. Clarify that IEEE 112 and NEMA MG-1 strictly define *voltage* unbalance limits (< 1%). 5.5% is an **empirical threshold derived from the ITSC dataset** under balanced supply.
3. **Does the hybrid system improve raw accuracy?** No. Random Forest provides 89.23% accuracy. Prolog provides **safety guardrails, explainable rule traces, and protection against silent false alarms**.

---

## O. Complete Handover Instructions for Claude AI

### 1. Mandatory Operating Instructions for Claude
1. **Read Entire Document First:** Do not propose architectural rewrites or reinvent existing components. Respect the verified implementation in `src/`.
2. **Do Not Rebuild ML or Prolog Components:** `src/data_loader.py`, `src/feature_extraction.py`, `src/train_model.py`, `src/diagnosis.pl`, `src/prolog_interface.py`, and `src/hybrid.py` are **100% complete, verified, and passing all tests**. Do not modify them unless explicitly instructed to fix a specific bug.
3. **Distinguish Local Health from Cloud State:** The local application is operational. The cloud deployment on AWS EC2 (`13.233.114.178`) is currently in an unverified/blocked state due to network/firewall filters and missing repository initialization.
4. **Step-by-Step Incremental Progress:** When continuing this project:
   * **Task 1:** Guide the user to initialize an independent Git repository for `IndusDiag-X`, configure `.gitignore`, and push to GitHub.
   * **Task 2:** Assist the user in authoring `Dockerfile` and `docker-compose.yml`.
   * **Task 3:** Help the user verify the AWS EC2 instance state via AWS Console, update Security Group rules, and test SSH connectivity from a network without port 22 blocking.
   * **Task 4:** Configure Nginx reverse proxy on the EC2 host.
   * **Task 5:** Author `.github/workflows/deploy.yml` for automated CI/CD.
5. **Enforce Security & Cost Guardrails:**
   * Never commit `.pem` keys or credentials to Git.
   * Restrict SSH access to `My IP`.
   * Keep resources within AWS Free Tier (`t3.micro`, 8 GB gp3 EBS).

### 2. Structured Handover Summary

* **Project Objective:** Deploy the verified IndusDiag-X explainable hybrid AI motor diagnosis system to AWS EC2 with Docker, Nginx, and GitHub Actions CI/CD.
* **Verified Current State:** 
  * Core Python & Prolog codebase 100% verified.
  * 10/10 automated tests passing in 15.7s.
  * Streamlit web UI operational locally (`http://localhost:8501`).
* **Last Known Successful Milestone:** Phase 5 comprehensive technical audit and test suite expansion (Oct 12, 2026).
* **Immediate Next Task:** Initialize Git repository inside `IndusDiag-X`, add `.gitignore`, commit verified files, and push to GitHub (`Phase 1` of roadmap).
* **Current Blockers:**
  * Git repo not yet initialized in `IndusDiag-X`.
  * Outbound SSH (port 22) and port 80 are blocked/intercepted by local campus network firewall.
  * AWS CLI and Docker are not installed on local Windows machine.
* **Critical File Paths:**
  * Web Application: `src/app.py`
  * Prolog Knowledge Base: `src/diagnosis.pl`
  * Subprocess Bridge: `src/prolog_interface.py`
  * Hybrid Decision Logic: `src/hybrid.py`
  * Test Suite: `tests/test_indusdiag.py`
  * Model Weights: `models/random_forest_model.joblib`
  * Key Pair File: `C:\Users\Onkar Yogi\Downloads\campusshare-devops-key.pem`
* **Definition of Done:** Web application accessible at `http://<EC2-IP>/` over the public internet, passing health check, and automatically deployed via GitHub Actions on git push.

---
*Report generated and validated autonomously by Antigravity Senior Engineering Assistant.*
