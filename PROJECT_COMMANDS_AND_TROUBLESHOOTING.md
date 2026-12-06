# INDUSDIAG-X: COMPLETE COMMAND REFERENCE & TROUBLESHOOTING PLAYBOOK
**Companion Operations Manual, Shell Commands, Cloud Automation Recipes, and Diagnostic Scripts**

---

* **Project Title:** IndusDiag-X: Explainable Hybrid AI Fault Diagnosis
* **Document Version:** 1.0.0 (Companion Reference Guide)
* **Target Audience:** DevOps Engineers, Cloud Architects, and Claude AI Assistant
* **Workspace Location:** `c:\Users\Onkar Yogi\OneDrive\Documents\College Documents\IndusDiag-X`

---

## 1. Local Environment Management & Testing Commands

### 1.1 Python & SWI-Prolog Pre-Flight Probes (PowerShell)
Execute this combined one-liner to verify all local runtimes and packages:

```powershell
python -c "import sys, sklearn, joblib, streamlit, numpy, pandas; print(f'Python: {sys.version.split()[0]} | scikit-learn: {sklearn.__version__} | joblib: {joblib.__version__} | Streamlit: {streamlit.__version__} | NumPy: {numpy.__version__} | Pandas: {pandas.__version__}')"; swipl --version; git --version
```

* **Expected Output:**
  ```text
  Python: 3.14.2 | scikit-learn: 1.9.1 | joblib: 1.6.0 | Streamlit: 1.65.0 | NumPy: 2.5.3 | Pandas: 3.0.6
  SWI-Prolog version 10.0.2 for x64-win64
  git version 2.47.1.windows.1
  ```

### 1.2 Automated Regression Test Suite
Run the 10 automated test cases with verbose reporting:

```powershell
python -m unittest tests/test_indusdiag.py -v
```

* **Expected Output:**
  ```text
  test_01_dataset_discovery_and_structure (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_02_feature_extraction_completeness_and_determinism (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_03_prolog_availability_and_basic_query (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_04_prolog_fault_detection_rule (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_05_hybrid_concordant_healthy (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_06_hybrid_concordant_fault (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_07_hybrid_conflict_handling (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_08_error_handling_malformed_input (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_09_hybrid_phase_discrepancy (tests.test_indusdiag.TestIndusDiagX) ... ok
  test_10_streamlit_app_headless_execution (tests.test_indusdiag.TestIndusDiagX) ... ok

  Ran 10 tests in ~15.7s
  OK
  ```

### 1.3 Offline Classifier Training & Serialization
Re-train the model, execute 5-Fold GroupKFold Cross-Validation, and update artifacts:

```powershell
python src/train_model.py
```

* **Expected Output:**
  ```text
  Dataset Size: 65 samples across 13 classes.
  Features: 35 dimensions.

  --- Model Evaluation Results (Group-Aware CV) ---
  Dummy Baseline Acc:       0.0769 (+/- 0.0000)
  Logistic Regression Acc:  0.6308 (+/- 0.2029), F1: 0.5615
  Random Forest Acc:        0.8923 (+/- 0.0784), F1: 0.8615
  Saved model to models/random_forest_model.joblib
  Saved metadata to models/model_metadata.json
  Saved confusion matrix to models/confusion_matrix.png
  ```

### 1.4 Launch Streamlit Web Application (Local)
Start the local web dashboard:

```powershell
python -m streamlit run src/app.py
```

* **Access URL:** `http://localhost:8501`

---

## 2. Git & Version Control Initialization Playbook

Currently, `IndusDiag-X` does not have an independent Git repository initialized. Follow these exact steps to set up version control:

```powershell
# Step 1: Change directory to project root
cd "c:\Users\Onkar Yogi\OneDrive\Documents\College Documents\IndusDiag-X"

# Step 2: Initialize Git with main branch
git init -b main

# Step 3: Create .gitignore file
@"
# Byte-compiled / optimized files
__pycache__/
*.py[cod]
*$py.class
venv/
.venv/
.env

# AWS and SSH Private Keys (CRITICAL: NEVER COMMIT)
*.pem
*.ppk
*.key
id_rsa
id_ed25519

# Microsoft Office temp locks
~$*
*.tmp

# Operating System & IDE metadata
.DS_Store
Thumbs.db
.vscode/
.idea/
"@ | Out-File -FilePath .gitignore -Encoding utf8

# Step 4: Add verified files and commit
git add .
git commit -m "feat: Initial release of IndusDiag-X verified hybrid AI diagnostic platform"

# Step 5: Create GitHub remote repository and push (using GitHub CLI)
gh repo create IndusDiag-X --public --source=. --remote=origin --push
```

---

## 3. AWS EC2 Cloud Networking & Connectivity Diagnostic Suite

### 3.1 Live Port Accessibility Probes (Run from Workstation)
Test whether the target EC2 instance (`13.233.114.178`) is reachable on essential ports:

```powershell
# Probe Port 22 (SSH)
Test-NetConnection 13.233.114.178 -Port 22

# Probe Port 80 (HTTP)
Test-NetConnection 13.233.114.178 -Port 80

# Probe Port 8501 (Streamlit direct)
Test-NetConnection 13.233.114.178 -Port 8501

# Inspect HTTP headers and verify origin server (bypassing browser cache)
curl.exe -v --max-time 10 http://13.233.114.178/
```

### 3.2 Secure SSH Login Command (Windows PowerShell)
Connect to the EC2 instance using the downloaded key pair:

```powershell
# Ensure key has correct restrictive permissions
icacls "$HOME\Downloads\campusshare-devops-key.pem" /inheritance:r /grant:r "$($env:USERNAME):(R)"

# Execute SSH connection
ssh -i "$HOME\Downloads\campusshare-devops-key.pem" ubuntu@13.233.114.178
```

* **If connection times out:** 
  1. Switch off campus/college Wi-Fi and connect via a Mobile Hotspot (college firewalls frequently filter outbound port 22).
  2. Open the AWS EC2 Management Console $\to$ Security Groups $\to$ Edit Inbound Rules $\to$ Set SSH Port 22 Source to `My IP`.

---

## 4. Ubuntu EC2 Server Provisioning & Setup Playbook

Execute these commands inside the remote Ubuntu EC2 terminal after establishing SSH:

### 4.1 System Update and Essential Package Installation
```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    swi-prolog \
    nginx \
    git \
    curl \
    htop \
    ufw
```

* **Verify SWI-Prolog on Linux:**
  ```bash
  swipl --version
  # Expected: SWI-Prolog version 9.x / 10.x for x86_64-linux
  ```

### 4.2 Clone Repository and Configure Virtual Environment
```bash
# Clone the repository
git clone https://github.com/OnkarYogi/IndusDiag-X.git
cd IndusDiag-X

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Run automated tests to verify environment parity
python -m unittest tests/test_indusdiag.py -v
```

### 4.3 Configure Systemd Service for Streamlit Daemon
Create a background service so that the Streamlit application restarts automatically on system boot or failure:

```bash
sudo nano /etc/systemd/system/indusdiag.service
```

* **Paste the following configuration:**
  ```ini
  [Unit]
  Description=IndusDiag-X Hybrid Diagnostic Web Application
  After=network.target

  [Service]
  User=ubuntu
  WorkingDirectory=/home/ubuntu/IndusDiag-X
  ExecStart=/home/ubuntu/IndusDiag-X/venv/bin/streamlit run src/app.py --server.port=8501 --server.address=127.0.0.1 --server.headless=true
  Restart=always
  RestartSec=10
  StandardOutput=journal
  StandardError=journal
  Environment=PYTHONUNBUFFERED=1

  [Install]
  WantedBy=multi-user.target
  ```

* **Enable and start the service:**
  ```bash
  sudo systemctl daemon-reload
  sudo systemctl enable indusdiag
  sudo systemctl start indusdiag
  sudo systemctl status indusdiag
  ```

### 4.4 Configure Nginx Reverse Proxy
Route public HTTP port 80 traffic into the internal Streamlit daemon:

```bash
sudo nano /etc/nginx/sites-available/indusdiag
```

* **Paste the following Nginx block:**
  ```nginx
  server {
      listen 80;
      server_name _;

      client_max_body_size 10M;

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

* **Enable site and restart Nginx:**
  ```bash
  sudo ln -sf /etc/nginx/sites-available/indusdiag /etc/nginx/sites-enabled/
  sudo rm -f /etc/nginx/sites-enabled/default
  sudo nginx -t
  sudo systemctl reload nginx
  ```

### 4.5 Configure Host Firewall (UFW)
```bash
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw enable
```

---

## 5. Docker Containerization Playbook

If container deployment is preferred, use the following files:

### 5.1 Dockerfile (`Dockerfile`)
```dockerfile
FROM python:3.11-slim-bookworm

# Install SWI-Prolog and curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    swi-prolog \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application assets
COPY src/ ./src/
COPY models/ ./models/
COPY dataset/ ./dataset/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
```

### 5.2 Docker Compose Recipe (`docker-compose.yml`)
```yaml
version: '3.8'

services:
  indusdiag:
    build: .
    container_name: indusdiag-app
    restart: unless-stopped
    ports:
      - "127.0.0.1:8501:8501"
    environment:
      - PYTHONUNBUFFERED=1
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501/_stcore/health"]
      interval: 30s
      timeout: 5s
      retries: 3
```

---

## 6. GitHub Actions Automated CI/CD Workflow (`.github/workflows/deploy.yml`)

Save this file in `.github/workflows/deploy.yml`:

```yaml
name: IndusDiag-X CI/CD Pipeline

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    name: Run Verification & Unit Tests
    runs-on: ubuntu-latest

    steps:
      - name: Checkout Source Code
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install System Dependencies (SWI-Prolog)
        run: |
          sudo apt-get update
          sudo apt-get install -y swi-prolog

      - name: Install Python Dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Execute Automated Test Suite (10 Tests)
        run: |
          python -m unittest tests/test_indusdiag.py -v

  deploy:
    name: Deploy to AWS EC2
    needs: test
    if: github.ref == 'refs/heads/main' && github.event_name == 'push'
    runs-on: ubuntu-latest

    steps:
      - name: Checkout Code
        uses: actions/checkout@v4

      - name: Configure SSH Key
        run: |
          mkdir -p ~/.ssh
          echo "${{ secrets.EC2_SSH_KEY }}" > ~/.ssh/id_rsa
          chmod 600 ~/.ssh/id_rsa
          ssh-keyscan -H ${{ secrets.EC2_HOST }} >> ~/.ssh/known_hosts

      - name: Deploy Application to EC2
        run: |
          ssh ubuntu@${{ secrets.EC2_HOST }} << 'EOF'
            set -e
            cd /home/ubuntu/IndusDiag-X || git clone https://github.com/OnkarYogi/IndusDiag-X.git /home/ubuntu/IndusDiag-X
            cd /home/ubuntu/IndusDiag-X
            git pull origin main
            source venv/bin/activate
            pip install -r requirements.txt
            python -m unittest tests/test_indusdiag.py
            sudo systemctl restart indusdiag
            sudo systemctl reload nginx
            curl -f http://127.0.0.1:8501/_stcore/health
          EOF
```

---
*Playbook authored for high-reliability deployment and autonomous AI execution.*
