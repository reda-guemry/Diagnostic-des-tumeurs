#!/usr/bin/env bash
# Prepare a fresh Ubuntu GPU VM to clone, train and push this repository.
#
#   bash scripts/cloud_setup.sh
#
# What it does:
#   1. Installs Docker, the NVIDIA container runtime, git and git-lfs.
#   2. Configures Docker to use the NVIDIA runtime and verifies `nvidia-smi`.
#   3. Creates an SSH deploy key and points `origin` at GitHub over SSH.
#
# The key is printed at the end. Add it to GitHub with **write access**:
#   Repository -> Settings -> Deploy keys -> Add deploy key -> Allow write access
#
# If the repository owner forbids deploy keys, see the PAT alternative printed
# at the end. Never paste a token into a tracked file.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

log() { printf '\n==> %s\n' "$*"; }
warn() { printf '\n[!] %s\n' "$*" >&2; }

if [[ "$(uname -s)" != "Linux" ]]; then
    warn "This script targets Linux. Continue manually on $(uname -s)."
    exit 1
fi

if ! command -v sudo >/dev/null 2>&1; then
    warn "sudo is required to install Docker and the NVIDIA runtime."
    exit 1
fi

log "Installing system packages"
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    git-lfs \
    gnupg \
    openssh-client

if ! command -v docker >/dev/null 2>&1; then
    log "Installing Docker from the official repository"
    sudo install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
        | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    sudo chmod a+r /etc/apt/keyrings/docker.gpg
    printf 'deb [arch=%s signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu %s stable\n' \
        "$(dpkg --print-architecture)" \
        "$(. /etc/os-release && printf '%s' "$VERSION_CODENAME")" \
        | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends \
        docker-ce \
        docker-ce-cli \
        containerd.io \
        docker-buildx-plugin \
        docker-compose-plugin
fi
docker compose version >/dev/null

log "Installing the NVIDIA container toolkit"
if ! command -v nvidia-ctk >/dev/null 2>&1; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends nvidia-container-toolkit
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

log "Checking the NVIDIA driver"
if ! nvidia-smi >/dev/null 2>&1; then
    warn "nvidia-smi failed. Install the NVIDIA driver for this VM before training."
fi

log "Verifying GPU access from Docker"
sudo docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi \
    || warn "Docker cannot see the GPU yet. Re-login and re-run this script, or check the driver."

if ! id -nG "$USER" | grep -qw docker; then
    log "Adding $USER to the docker group (re-login required for non-sudo docker)"
    sudo usermod -aG docker "$USER"
fi

log "Configuring Git identity"
if [[ -z "$(git config --global user.name || true)" ]]; then
    if [[ -n "${GIT_NAME:-}" && -n "${GIT_EMAIL:-}" ]]; then
        git config --global user.name "$GIT_NAME"
        git config --global user.email "$GIT_EMAIL"
    elif [[ -t 0 ]]; then
        read -r -p "Git author name: " git_name
        read -r -p "Git author email: " git_email
        git config --global user.name "$git_name"
        git config --global user.email "$git_email"
    else
        warn "Set GIT_NAME and GIT_EMAIL, or run git config --global user.name/user.email"
    fi
fi
git lfs install

log "Configuring SSH access to GitHub"
mkdir -p "$HOME/.ssh"
chmod 700 "$HOME/.ssh"
KEY="$HOME/.ssh/id_ed25519"
if [[ ! -f "$KEY" ]]; then
    ssh-keygen -t ed25519 -C "btd-cloud-$(hostname)" -f "$KEY" -N ""
fi

if ! grep -q "Host github.com" "$HOME/.ssh/config" 2>/dev/null; then
    cat >> "$HOME/.ssh/config" <<'EOF'
Host github.com
    HostName github.com
    User git
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
EOF
    chmod 600 "$HOME/.ssh/config"
fi

ssh-keyscan -t ed25519 github.com >> "$HOME/.ssh/known_hosts" 2>/dev/null || true
sort -u "$HOME/.ssh/known_hosts" -o "$HOME/.ssh/known_hosts"

remote_url="$(git remote get-url origin)"
repo_path="$(printf '%s' "$remote_url" \
    | sed -E 's#^https?://([^@/]+@)?github\.com/##; s#^ssh://git@github\.com/##; s#^git@github\.com:##; s#\.git$##; s#/$##')"
ssh_url="git@github.com:${repo_path}.git"
git remote set-url origin "$ssh_url"

log "Testing GitHub authentication (a 'successfully authenticated' message is expected)"
ssh -o StrictHostKeyChecking=accept-new -T git@github.com || true

cat <<EOF

================================================================================
Add this public key to GitHub as a Deploy Key WITH WRITE ACCESS:

$(cat "$KEY.pub")

  https://github.com/${repo_path}/settings/keys

Then verify:

  cd "$REPO_ROOT"
  git fetch origin
  git push origin HEAD:main

Alternative: fine-grained Personal Access Token (if deploy keys are disabled)
  1. Create a token with "Contents: Read and write" for this repository.
  2. Install and authenticate the GitHub CLI, then let it store the credential:
       gh auth login --with-token <<< "github_pat_..."
  3. Keep origin on HTTPS:
       git remote set-url origin https://github.com/${repo_path}.git
  Never commit the token. Rotate it after use.

GPU check:
  sudo docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi

Build (once; the runtime image is used by MLflow):
  sudo docker compose --profile train \\
    -f docker-compose.yml -f docker-compose.train.yml build

Train:
  sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \\
    run --rm train btd-inception --epochs 30 --fine-tune-epochs 20
  sudo docker compose -f docker-compose.yml -f docker-compose.train.yml \\
    run --rm train btd-yolo --epochs 30 --imgsz 640 --batch 32

Push weights:
  bash scripts/push_models.sh "Add cloud-trained weights"
================================================================================
EOF
