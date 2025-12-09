import subprocess
import sys
import os

def run_script(script_path):
    """Runs a python script and checks for errors."""
    print(f"==================================================")
    print(f"Running {script_path}...")
    print(f"==================================================")
    try:
        # Run the script using the current python interpreter
        result = subprocess.run([sys.executable, script_path], check=True)
        print(f"Successfully ran {script_path}\n")
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_path}. Exit code: {e.returncode}")
        sys.exit(1)

def main():
    # Define the sequence of scripts to run
    scripts = [
        "scripts/features_engineering.py",
        "scripts/gridsearch.py",
        "scripts/model_selection.py",
        "scripts/create_signal.py",
        "scripts/strategy.py"
    ]

    print("Starting End-to-End Pipeline Execution...\n")

    for script in scripts:
        if not os.path.exists(script):
            print(f"Error: Script {script} not found!")
            sys.exit(1)
        run_script(script)

    print("==================================================")
    print("Pipeline Completed Successfully!")
    print("==================================================")
    print("You can now view the results in the 'results/' directory")
    print("or run the dashboard with: streamlit run app.py")

if __name__ == "__main__":
    main()
