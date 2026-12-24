import os
import sys

# Make src/ importable for all test modules (src layout, no packaging yet).
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
