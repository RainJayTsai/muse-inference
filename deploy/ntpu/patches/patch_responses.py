"""Install the Responses bridge alongside the existing FastAPI routes."""
from pathlib import Path
from sysconfig import get_path

root = Path(get_path("purelib")) / "muse_inference"
runtime = root / "runtime.py"
marker = "        hud = app.state.telemetry"
source = runtime.read_text()
if source.count(marker) != 1 or "muse_responses" in source:
    raise RuntimeError("Review Responses hook for this Muse version")
source = source.replace(marker, '''        from .muse_responses import install
        # Bind only to the same server, never to a client-supplied Host header.
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(settings.host, settings.host)
        if ":" in host:
            host = f"[{host}]"
        install(app, f"http://{host}:{settings.port}")
''' + marker)
module = Path(__file__).with_name("muse_responses.py").read_text()
compile(module, "muse_responses.py", "exec")
compile(source, str(runtime), "exec")
(root / "muse_responses.py").write_text(module)
runtime.write_text(source)
