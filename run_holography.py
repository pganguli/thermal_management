#!/usr/bin/env python3
"""Entry point: run the DPRC workload under one scheme.

    python run_holography.py --scheme threshold_dwell --prepare-platform

Same as ``python -m holosched``. See ``--help`` and README.md.
"""

from holosched.cli import main

if __name__ == "__main__":
    main()
