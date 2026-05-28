"""Utility functions for the ML system."""

import os
from pathlib import Path
from datetime import datetime
from typing import Optional


def get_run_id() -> str:
    """Generate a unique run ID based on timestamp."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_output_dir(output_dir: Optional[Path] = None) -> Path:
    """Create output directory for reports."""
    if output_dir is None:
        run_id = get_run_id()
        output_dir = Path("reports") / run_id
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def ensure_plots_dir(output_dir: Path) -> Path:
    """Ensure plots subdirectory exists."""
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir
