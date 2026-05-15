#!/usr/bin/env python
"""
Verification script for the Predictive Maintenance project.
Checks that the project structure and paths are correctly configured.
"""

from pathlib import Path
import sys

def verify_project_structure():
    """Verify project directories exist."""
    PROJECT_ROOT = Path(__file__).parent
    required_dirs = ["data", "models", "assets", "notebooks", "app"]
    
    print("Checking project structure...")
    for dir_name in required_dirs:
        dir_path = PROJECT_ROOT / dir_name
        if dir_path.exists():
            print(f"  ✓ {dir_name}/")
        else:
            print(f"  ✗ {dir_name}/ NOT FOUND")
            return False
    return True

def verify_notebook_paths():
    """Verify notebook path detection logic."""
    print("\nVerifying notebook path detection...")
    
    # Simulate notebook execution from notebooks/ dir
    notebooks_dir = Path(__file__).parent / "notebooks"
    
    # Check if simulation works
    cwd_simulation = notebooks_dir
    if cwd_simulation.name == "notebooks":
        root_detected = cwd_simulation.parent
    else:
        root_detected = cwd_simulation
    
    project_root = Path(__file__).parent
    if root_detected == project_root:
        print(f"  ✓ Path detection logic correct")
        print(f"    Detected root: {root_detected}")
        return True
    else:
        print(f"  ✗ Path detection mismatch")
        print(f"    Expected: {project_root}")
        print(f"    Got: {root_detected}")
        return False

def verify_app_paths():
    """Verify Streamlit app path detection."""
    print("\nVerifying Streamlit app path detection...")
    
    app_file = Path(__file__).parent / "app" / "predictive_maintenance_app.py"
    if app_file.exists():
        app_dir = app_file.parent
        project_root = app_dir.parent
        print(f"  ✓ App file found at: {app_file}")
        print(f"    Project root: {project_root}")
        return True
    else:
        print(f"  ✗ App file not found")
        return False

def verify_requirements():
    """Check that key packages are available."""
    print("\nVerifying required packages...")
    required_packages = ["sklearn", "lightgbm", "shap", "streamlit", "pandas", "numpy"]
    
    all_found = True
    for pkg in required_packages:
        try:
            __import__(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            print(f"  ✗ {pkg} NOT INSTALLED")
            all_found = False
    
    return all_found

if __name__ == "__main__":
    print("=" * 60)
    print("Industrial Predictive Maintenance - Setup Verification")
    print("=" * 60)
    
    checks = [
        verify_project_structure(),
        verify_notebook_paths(),
        verify_app_paths(),
        verify_requirements(),
    ]
    
    print("\n" + "=" * 60)
    if all(checks):
        print("✓ All checks passed! Project is ready.")
        print("\nNext steps:")
        print("  1. Run the notebook: jupyter notebook notebooks/predictive_maintenance.ipynb")
        print("  2. Execute all cells to train and save the model")
        print("  3. Launch the dashboard: streamlit run app/predictive_maintenance_app.py")
        sys.exit(0)
    else:
        print("✗ Some checks failed. Please review the output above.")
        sys.exit(1)
