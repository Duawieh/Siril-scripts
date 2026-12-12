#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
MeteorMonitor.py — put this file in %APPDATA%\\siril\\scripts\\

Siril lists every file in that folder in the Scripts menu, so the real plugin has to
live somewhere reachable from the menu. Copying the sources in there means editing two
places forever; this launcher instead points Siril at the git checkout.

Edit REPO_DIR once (or set the SIRIL_SCRIPTS_REPO environment variable).
"""

import os
import runpy
import sys

REPO_DIR = os.environ.get("SIRIL_SCRIPTS_REPO", r"E:/DUA's Projects/Coding/Siril-scripts")
TARGET = os.path.join(REPO_DIR, "Meteor-Monitor", "siril_meteor_plugin.py")


def _run():
    if not os.path.isfile(TARGET):
        raise SystemExit(
            f"Meteor Monitor: cannot find {TARGET}\n"
            f"Edit REPO_DIR in {os.path.abspath(__file__)} or set SIRIL_SCRIPTS_REPO."
        )
    # meteor_scan.py sits next to the plugin; the plugin also inserts its own directory,
    # but doing it here makes tracebacks read sanely.
    sys.path.insert(0, os.path.dirname(TARGET))
    runpy.run_path(TARGET, run_name="__main__")


# The guard matters: on Windows, multiprocessing spawns by re-importing the __main__
# module, and an unguarded runpy here would open a second copy of the plugin window in
# every worker process.
if __name__ == "__main__":
    _run()
