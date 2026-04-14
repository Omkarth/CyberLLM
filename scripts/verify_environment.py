#!/usr/bin/env python3
"""
CyberLLM — Environment Verification Script
Run this first to make sure your MacBook Air M4 is ready.

Usage:
    python scripts/verify_environment.py
"""

import sys
import platform
import subprocess
import shutil
from pathlib import Path


def header(text):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")


def check(name, passed, detail=""):
    status = "✅ PASS" if passed else "❌ FAIL"
    msg = f"  {status}  {name}"
    if detail:
        msg += f"  →  {detail}"
    print(msg)
    return passed


def main():
    results = []
    
    # ─── System Info ───
    header("System Information")
    print(f"  Platform:  {platform.platform()}")
    print(f"  Machine:   {platform.machine()}")
    print(f"  Python:    {sys.version}")
    
    is_arm = platform.machine() in ("arm64", "aarch64")
    is_mac = platform.system() == "Darwin"
    results.append(check("Apple Silicon (ARM64)", is_arm, platform.machine()))
    results.append(check("macOS", is_mac, platform.system()))
    
    # ─── Python Version ───
    header("Python")
    py_ok = sys.version_info >= (3, 10)
    results.append(check(
        "Python >= 3.10", py_ok,
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ))
    
    # ─── PyTorch ───
    header("PyTorch")
    try:
        import torch
        results.append(check("PyTorch installed", True, torch.__version__))
        
        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        results.append(check("MPS (Metal) backend", mps_available))
        
        if mps_available:
            # Quick MPS test
            try:
                x = torch.randn(4, 4, device="mps")
                y = x @ x.T
                _ = y.cpu()
                results.append(check("MPS tensor operations", True))
            except Exception as e:
                results.append(check("MPS tensor operations", False, str(e)))
        
        # Check BF16 support
        try:
            x = torch.randn(4, 4, dtype=torch.bfloat16)
            results.append(check("BFloat16 support", True))
        except Exception:
            results.append(check("BFloat16 support", False, "FP16 will be used instead"))
            
    except ImportError:
        results.append(check("PyTorch installed", False, "pip install torch torchvision torchaudio"))
    
    # ─── ML Libraries ───
    header("ML Libraries")
    
    libs = {
        "transformers": "pip install transformers",
        "datasets": "pip install datasets",
        "tokenizers": "pip install tokenizers",
        "accelerate": "pip install accelerate",
        "sentencepiece": "pip install sentencepiece",
        "yaml": "pip install pyyaml",
        "wandb": "pip install wandb",
        "einops": "pip install einops",
    }
    
    for lib, install_cmd in libs.items():
        try:
            mod = __import__(lib if lib != "yaml" else "yaml")
            ver = getattr(mod, "__version__", "installed")
            results.append(check(lib, True, ver))
        except ImportError:
            results.append(check(lib, False, install_cmd))
    
    # ─── MLX (Apple's ML Framework) ───
    header("MLX (Apple Native ML)")
    try:
        import mlx.core as mx
        results.append(check("MLX installed", True, mx.__version__ if hasattr(mx, "__version__") else "installed"))
        
        # Quick MLX test
        try:
            a = mx.ones((4, 4))
            b = a @ a
            mx.eval(b)
            results.append(check("MLX operations", True))
        except Exception as e:
            results.append(check("MLX operations", False, str(e)))
    except ImportError:
        results.append(check("MLX installed", False, "pip install mlx mlx-lm"))
    
    # ─── Optional: PEFT, TRL ───
    header("Optional Libraries (for fine-tuning)")
    optional = {
        "peft": "pip install peft",
        "trl": "pip install trl",
    }
    for lib, install_cmd in optional.items():
        try:
            mod = __import__(lib)
            ver = getattr(mod, "__version__", "installed")
            results.append(check(lib, True, ver))
        except ImportError:
            print(f"  ⚪ SKIP  {lib}  →  Install later: {install_cmd}")
    
    # ─── System Tools ───
    header("System Tools")
    tools = {
        "git": "brew install git",
        "wget": "brew install wget",
    }
    for tool, install_cmd in tools.items():
        found = shutil.which(tool) is not None
        results.append(check(tool, found, shutil.which(tool) or install_cmd))
    
    # ─── Memory ───
    header("System Resources")
    if is_mac:
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True
            )
            mem_bytes = int(result.stdout.strip())
            mem_gb = mem_bytes / (1024**3)
            mem_ok = mem_gb >= 15
            results.append(check(
                f"RAM >= 16 GB", mem_ok,
                f"{mem_gb:.0f} GB unified memory"
            ))
        except Exception:
            print("  ⚪ SKIP  Could not detect memory")
    
    # ─── Disk Space ───
    try:
        usage = shutil.disk_usage(Path.home())
        free_gb = usage.free / (1024**3)
        disk_ok = free_gb >= 50
        results.append(check(
            "Free disk >= 50 GB", disk_ok,
            f"{free_gb:.0f} GB free"
        ))
    except Exception:
        print("  ⚪ SKIP  Could not check disk space")
    
    # ─── Project Structure ───
    header("Project Structure")
    project_root = Path(__file__).parent.parent
    expected_dirs = [
        "model", "tokenizer", "data", "data/raw", "data/processed",
        "data/pipeline", "training", "inference", "eval", "configs",
        "scripts", "tests"
    ]
    for d in expected_dirs:
        exists = (project_root / d).exists()
        results.append(check(f"Directory: {d}/", exists))
    
    config_exists = (project_root / "configs" / "model_125m.yaml").exists()
    results.append(check("Config: model_125m.yaml", config_exists))
    
    # ─── Model Config Validation ───
    header("Model Config Validation")
    try:
        sys.path.insert(0, str(project_root))
        from model.config import ModelConfig
        
        cfg = ModelConfig.small_125m()
        params = cfg.estimate_params()
        print(f"  125M Config: {params['total']:,} parameters ({params['total_millions']:.1f}M)")
        results.append(check("Config loads and validates", True))
        
        mem = cfg.estimate_memory()
        print(f"  Training memory (BF16): {mem['training_with_activations_gb']:.1f} GB")
        print(f"  Inference memory (4-bit): {mem['inference_4bit_gb']:.2f} GB")
        results.append(check("Parameter counting works", True))
        
    except Exception as e:
        results.append(check("Config validation", False, str(e)))
    
    # ─── Summary ───
    header("SUMMARY")
    passed = sum(results)
    total = len(results)
    failed = total - passed
    
    print(f"\n  Passed: {passed}/{total}")
    if failed > 0:
        print(f"  Failed: {failed}")
        print(f"\n  Fix the ❌ items above before proceeding to Phase 2.")
    else:
        print(f"\n  🎉 All checks passed! Your environment is ready.")
        print(f"  Next step: Phase 2 — Tokenizer & Data Pipeline")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
