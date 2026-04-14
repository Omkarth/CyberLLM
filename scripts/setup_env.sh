#!/bin/bash
# ============================================================================
# CyberLLM — Environment Setup for MacBook Air M4
# Run: chmod +x scripts/setup_env.sh && ./scripts/setup_env.sh
# ============================================================================

set -e

echo "╔════════════════════════════════════════════════════════════╗"
echo "║        CyberLLM — M4 MacBook Air Setup                   ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# ── Check we're on macOS ARM ──
if [[ "$(uname)" != "Darwin" ]]; then
    echo "⚠️  This script is designed for macOS. Adapt for your OS."
    exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "⚠️  Expected Apple Silicon (arm64). Got: $(uname -m)"
fi

# ── Homebrew ──
echo "━━━ Checking Homebrew ━━━"
if ! command -v brew &> /dev/null; then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
else
    echo "✅ Homebrew already installed: $(brew --version | head -1)"
fi

# ── Python via pyenv ──
echo ""
echo "━━━ Checking Python ━━━"
if ! command -v pyenv &> /dev/null; then
    echo "Installing pyenv..."
    brew install pyenv
    
    # Add to shell config
    SHELL_RC="$HOME/.zshrc"
    if [[ -f "$HOME/.bashrc" ]] && [[ ! -f "$HOME/.zshrc" ]]; then
        SHELL_RC="$HOME/.bashrc"
    fi
    
    echo '' >> "$SHELL_RC"
    echo '# pyenv' >> "$SHELL_RC"
    echo 'export PYENV_ROOT="$HOME/.pyenv"' >> "$SHELL_RC"
    echo 'command -v pyenv >/dev/null || export PATH="$PYENV_ROOT/bin:$PATH"' >> "$SHELL_RC"
    echo 'eval "$(pyenv init -)"' >> "$SHELL_RC"
    
    echo "⚠️  pyenv installed. Restart your terminal, then re-run this script."
    exit 0
else
    echo "✅ pyenv installed"
fi

# Install Python 3.11 if not present
PYTHON_VERSION="3.11.8"
if ! pyenv versions | grep -q "$PYTHON_VERSION"; then
    echo "Installing Python $PYTHON_VERSION..."
    pyenv install "$PYTHON_VERSION"
fi

# Set as local version for this project
pyenv local "$PYTHON_VERSION"
echo "✅ Python $(python --version)"

# ── Create virtual environment ──
echo ""
echo "━━━ Setting up virtual environment ━━━"
if [[ ! -d ".venv" ]]; then
    python -m venv .venv
    echo "✅ Created virtual environment: .venv/"
else
    echo "✅ Virtual environment already exists"
fi

source .venv/bin/activate
echo "✅ Activated .venv ($(python --version))"

# ── Install dependencies ──
echo ""
echo "━━━ Installing Python packages ━━━"
pip install --upgrade pip setuptools wheel

echo "Installing core requirements..."
pip install -r requirements.txt

echo ""
echo "Installing MLX (Apple Silicon inference)..."
pip install mlx mlx-lm

# ── System tools ──
echo ""
echo "━━━ System tools ━━━"
for tool in wget git; do
    if ! command -v $tool &> /dev/null; then
        echo "Installing $tool..."
        brew install $tool
    else
        echo "✅ $tool installed"
    fi
done

# ── W&B login reminder ──
echo ""
echo "━━━ Weights & Biases ━━━"
if [[ -f "$HOME/.netrc" ]] && grep -q "api.wandb.ai" "$HOME/.netrc"; then
    echo "✅ W&B credentials found"
else
    echo "⚠️  Run 'wandb login' to set up experiment tracking"
    echo "   (Free account at wandb.ai)"
fi

# ── Verify ──
echo ""
echo "━━━ Running verification ━━━"
python scripts/verify_environment.py

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Setup complete! Activate your env with:                  ║"
echo "║    source .venv/bin/activate                              ║"
echo "║                                                           ║"
echo "║  Next: python scripts/count_params.py --test              ║"
echo "╚════════════════════════════════════════════════════════════╝"
