"""
Comprehensive setup verification script
Checks all dependencies, models, data, and configurations
"""

import sys
import os
import json
from pathlib import Path

print("\n" + "="*70)
print("PROJECT SETUP VERIFICATION")
print("="*70)

# Track results
results = []

def check(name, condition, details=""):
    """Helper function to check and log conditions"""
    status = "✓" if condition else "✗"
    results.append((name, condition, status))
    detail_str = f" ({details})" if details else ""
    print(f"{status} {name}{detail_str}")
    return condition

print("\n[1] PYTHON & VIRTUAL ENVIRONMENT")
print("-" * 70)
check("Python version", sys.version_info >= (3, 8), f"v{sys.version_info.major}.{sys.version_info.minor}")
venv_active = "VIRTUAL_ENV" in os.environ or ".venv" in sys.prefix
check("Virtual environment active", venv_active, f"Path: {sys.prefix}")

print("\n[2] REQUIRED PACKAGES")
print("-" * 70)

packages_ok = True
required_packages = {
    "torch": "PyTorch",
    "transformers": "HuggingFace Transformers",
    "datasets": "HuggingFace Datasets",
    "numpy": "NumPy",
    "tqdm": "TQDM",
    "sklearn": "Scikit-learn",
}

for pkg_import, pkg_name in required_packages.items():
    try:
        __import__(pkg_import)
        check(f"  {pkg_name}", True, f"import {pkg_import}")
    except ImportError:
        check(f"  {pkg_name}", False, f"missing: install with 'pip install {pkg_import}'")
        packages_ok = False

print("\n[3] PROJECT MODELS")
print("-" * 70)

models = {
    "roberta-cuad-finetuned": "Main inference model (RECOMMENDED)",
    "roberta-cuad-finetuned-cuadv1": "Alternative fine-tuned",
    "roberta-cuad-trained-enhanced": "Enhanced training model",
    "roberta-cuad-trained-full": "Full training model",
}

for model_name, description in models.items():
    model_path = Path(model_name)
    exists = model_path.exists()
    files = ""
    if exists:
        files_in_model = list(model_path.glob("*"))
        files = f", {len(files_in_model)} files"
    check(f"  {model_name}", exists, description + files)

print("\n[4] DATA FILES")
print("-" * 70)

data_files = {
    "CUAD_v1/CUAD_v1.json": "Main CUAD dataset",
    "CUAD_v1/master_clauses.csv": "Master clauses",
    "CUAD_v1/full_contract_txt/": "Contract text files",
    "CUAD_v1/full_contract_pdf/": "Contract PDF files",
}

for data_path, description in data_files.items():
    path = Path(data_path)
    exists = path.exists()
    
    if exists and data_path.endswith(".json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            details = f", {len(data.get('data', []))} articles"
        except:
            details = ", (error reading)"
    elif exists and path.is_dir():
        details = f", {len(list(path.glob('*')))} items"
    else:
        details = ""
    
    check(f"  {data_path}", exists, description + details)

print("\n[5] KEY PYTHON SCRIPTS")
print("-" * 70)

scripts = {
    "inference.py": "Load and use model for inference",
    "evaluate.py": "Evaluate model on CUAD data",
    "finetune_cuad_fixed.py": "Fine-tune model",
    "test_model_auto.py": "Test model",
    "clause_extraction.py": "Clause extraction module",
    "comprehensive_test_suite.py": "Full test suite",
}

for script, description in scripts.items():
    path = Path(script)
    check(f"  {script}", path.exists(), description)

print("\n[6] CONFIGURATION")
print("-" * 70)

# Check if main model can be loaded (without actually loading to save time)
main_model_path = Path("roberta-cuad-finetuned")
model_files = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
all_model_files = all((main_model_path / f).exists() for f in model_files)
check("Main model files complete", all_model_files, "roberta-cuad-finetuned/")

print("\n[7] SPECIAL FEATURES")
print("-" * 70)

special_features = {
    "clause_extraction.py": "Clause Extraction Module",
    "integration_example.py": "Integration Pipeline Example",
    "comprehensive_test_suite.py": "Comprehensive Test Suite",
    "CLAUSE_EXTRACTION_README.md": "Clause Extraction Docs",
}

for feature_file, feature_name in special_features.items():
    path = Path(feature_file)
    check(f"  {feature_name}", path.exists(), feature_file)

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

total_checks = len(results)
passed_checks = sum(1 for _, condition, _ in results if condition)
failed_checks = total_checks - passed_checks

print(f"\nTotal Checks: {total_checks}")
print(f"Passed: {passed_checks} ✓")
print(f"Failed: {failed_checks} ✗")

if failed_checks == 0:
    print("\n✓✓✓ ALL CHECKS PASSED! System is ready to use. ✓✓✓")
    print("\nQuick Start Commands:")
    print("  1. Inference test:    python test_model_auto.py")
    print("  2. Evaluate model:    python evaluate.py")
    print("  3. Run inference:     python inference.py")
    print("  4. Clause extraction: python clause_extraction.py")
else:
    print(f"\n✗ {failed_checks} check(s) failed. See details above.")
    print("\nTo fix missing packages:")
    print("  pip install -r requirements.txt")

print("\n" + "="*70 + "\n")
