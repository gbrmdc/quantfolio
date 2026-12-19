"""Public Streamlit entry point. The data source is fixed on the server."""

from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).with_name("app.py")), init_globals={"PUBLIC_APP": True})
