"""Run the Part E verification workflow without retraining."""

from pathlib import Path
import os
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run_check(script, args=None, expected_exit=0):
    """Execute a verification script and check its exit status."""

    args = args or []

    command = [sys.executable, script, *args]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    print("\n" + "=" * 70, flush=True)
    print("Running:", " ".join(command), flush=True)
    print("Expected exit code:", expected_exit, flush=True)
    print("=" * 70, flush=True)

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=False
    )

    if result.returncode != expected_exit:
        raise RuntimeError(
            f"{script}: expected exit {expected_exit}, "
            f"received {result.returncode}"
        )

    print("CHECK PASSED", flush=True)


def main():
    checks = [
        ("tests/api_checks.py", [], 0),
        ("mlops/pipeline_gates.py", [], 0),
        (
            "mlops/pipeline_gates.py",
            ["--simulate-failure"],
            1
        ),
        (
            "mlops/pipeline_gates.py",
            ["--min-minority-share", "0.10"],
            1
        ),
        ("tests/monitoring_checks.py", [], 0),
        ("mlops/drift.py", [], 0),
        ("mlops/responsible_ai.py", [], 0),
        ("mlops/privacy_audit.py", [], 0),
        ("mlops/human_oversight.py", [], 0),
    ]

    for script, args, expected_exit in checks:
        run_check(script, args, expected_exit)

    print("\nALL PART E VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    main()
