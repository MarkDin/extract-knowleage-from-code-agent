"""Shell integration — dk init / dk init --uninstall / dk init --notify.

Uses guarded markers for safe install/uninstall:
  # >>> dk-init >>>
  ... content ...
  # <<< dk-init <<<

Supports zsh and bash. Detects shell from $SHELL.
"""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

MARKER_START = "# >>> dk-init >>>"
MARKER_END = "# <<< dk-init <<<"

WELCOME_LINE = 'eval "$(dk today 2>/dev/null)"'


def _get_rc_path() -> Path:
    """Detect shell RC file path."""
    shell = os.environ.get("SHELL", "/bin/zsh")
    home = Path.home()

    if "zsh" in shell:
        return home / ".zshrc"
    elif "bash" in shell:
        return home / ".bashrc"
    else:
        return home / ".profile"


def _read_rc(rc_path: Path) -> str:
    """Read RC file content."""
    if not rc_path.exists():
        return ""
    return rc_path.read_text(encoding="utf-8")


def _has_markers(content: str) -> bool:
    """Check if RC file already has dk markers."""
    return MARKER_START in content


def init_shell() -> str:
    """Install dk welcome into shell RC. Returns status message."""
    rc_path = _get_rc_path()
    content = _read_rc(rc_path)

    if _has_markers(content):
        return f"dk init already present in {rc_path}"

    block = f"\n{MARKER_START}\n{WELCOME_LINE}\n{MARKER_END}\n"

    # Append to RC file
    with open(rc_path, "a", encoding="utf-8") as f:
        f.write(block)

    return f"Added dk welcome to {rc_path}. Restart your shell or run: source {rc_path}"


def uninstall_shell() -> str:
    """Remove dk welcome from shell RC. Returns status message."""
    rc_path = _get_rc_path()
    content = _read_rc(rc_path)

    if not _has_markers(content):
        return f"No dk init markers found in {rc_path}. Nothing to remove."

    # Remove the marked block
    lines = content.split("\n")
    new_lines: list[str] = []
    inside = False

    for line in lines:
        if MARKER_START in line:
            inside = True
            continue
        if MARKER_END in line:
            inside = False
            continue
        if not inside:
            new_lines.append(line)

    # Remove trailing blank lines that might be left
    while new_lines and not new_lines[-1].strip():
        new_lines.pop()

    with open(rc_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")

    return f"Removed dk init from {rc_path}. Restart your shell."


def init_notify() -> str:
    """Install macOS launchd plist for daily notifications at 9:00."""
    if platform.system() != "Darwin":
        return "macOS notifications only supported on macOS."

    plist_name = "com.devknowledge.daily-scan"
    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{plist_name}.plist"

    dk_bin = _find_dk_binary()

    plist_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{plist_name}</string>
    <key>ProgramArguments</key>
    <array>
        <string>{dk_bin}</string>
        <string>scan</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key>
        <integer>9</integer>
        <key>Minute</key>
        <integer>0</integer>
    </dict>
    <key>StandardOutPath</key>
    <string>{Path.home()}/.dk/logs/notify.log</string>
    <key>StandardErrorPath</key>
    <string>{Path.home()}/.dk/logs/notify.err</string>
</dict>
</plist>
"""

    # Ensure log dir
    (Path.home() / ".dk" / "logs").mkdir(parents=True, exist_ok=True)

    plist_path.write_text(plist_content, encoding="utf-8")

    # Load the plist
    subprocess.run(["launchctl", "unload", str(plist_path)], capture_output=True)
    subprocess.run(["launchctl", "load", str(plist_path)], capture_output=True)

    return f"Installed daily scan at 9:00 via launchd.\nPlist: {plist_path}"


def _find_dk_binary() -> str:
    """Find the dk binary path."""
    # Try 'which dk'
    result = subprocess.run(["which", "dk"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    # Fallback to python -m
    import sys
    return f"{sys.executable} -m devknowledge"
