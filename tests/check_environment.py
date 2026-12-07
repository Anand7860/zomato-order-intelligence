
import sys
import platform
import importlib

print("=" * 50)
print("ZOMATO PROJECT - ENVIRONMENT CHECK")
print("=" * 50)

print("Python version:", sys.version)
print("Python path:", sys.executable)
print("Operating system:", platform.system())
print("Architecture:", platform.machine())

libraries = [
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "joblib"
]

failed = []

print("\nLibrary verification:\n")

for library in libraries:
    try:
        module = importlib.import_module(library)
        version = getattr(module, "__version__", "Unknown")
        print(f"PASS | {library}: {version}")

    except Exception as error:
        failed.append(library)
        print(f"FAIL | {library}: {error}")

if failed:
    raise SystemExit(f"Failed libraries: {failed}")

print("\nAll libraries imported successfully!")
