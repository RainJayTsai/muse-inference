"""Expose Muse's existing HTTP waiting queue limit in config.toml."""
from pathlib import Path
import sysconfig

root = Path(sysconfig.get_path("purelib")) / "muse_inference"

def insert_before(filename, marker, addition):
    path = root / filename
    source = path.read_text()
    if source.count(marker) != 1 or 'max_queued_requests' in source:
        raise RuntimeError(f"Review queue patch for {path}: upstream source changed")
    updated = source.replace(marker, addition + marker)
    compile(updated, str(path), "exec")
    path.write_text(updated)

insert_before("config.py", "    prefix_cache_entries: int = Field(ge=0)",
              "    max_queued_requests: int | None = Field(default=None, ge=0, le=2147483647)\n")
insert_before("glimmer.py", "    if settings.prefix_cache_entries > 0 and settings.prefix_checkpoint_prompt_end",
              '    if settings.max_queued_requests is not None:\n'
              '        options.extend(["--max-queued-requests", str(settings.max_queued_requests)])\n')
