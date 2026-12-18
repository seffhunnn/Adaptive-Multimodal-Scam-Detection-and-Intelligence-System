"""
Temporary Working Directory Lifecycle and Privacy Cleanup.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path
import logging

logger = logging.getLogger("backend_cleanup")


def create_temp_workspace(prefix: str = "scam_audit_") -> Path:
    """Create an isolated, dedicated temporary directory for a single analysis."""
    unique_id = uuid.uuid4().hex[:8]
    temp_dir = Path(tempfile.mkdtemp(prefix=f"{prefix}{unique_id}_"))
    return temp_dir


def cleanup_temp_workspace(workspace_dir: Path | None) -> None:
    """
    Safely delete temporary working directory and all its files.
    Enforces privacy by ensuring zero lingering audio or transcripts.
    """
    if workspace_dir and workspace_dir.exists():
        try:
            shutil.rmtree(workspace_dir, ignore_errors=True)
        except Exception as e:
            logger.warning(f"Failed to delete temporary directory {workspace_dir}: {e}")

