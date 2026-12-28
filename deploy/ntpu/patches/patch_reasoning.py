"""Support a per-server default for Glimmer 1.5 without overriding client choices."""
from pathlib import Path
import sysconfig

root = Path(sysconfig.get_path("purelib")) / "muse_inference"

def replace(filename, old, new):
    path = root / filename
    source = path.read_text()
    if source.count(old) != 1 or "default_reasoning_effort" in source:
        raise RuntimeError(f"Review Muse reasoning patch for {filename}")
    updated = source.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_text(updated)

field = "    reasoning_efforts: list[ReasoningEffort]"
replace("config.py", field, field + "\n    default_reasoning_effort: ReasoningEffort | None = None")
replace("_glimmer_chat.py", "        if controls:", """        if not controls and self.default_reasoning_effort is not None:
            controls.append(self.default_reasoning_effort)
        if controls:""")
chat = root / "_glimmer_chat.py"
source = chat.read_text().replace("class SelectedTemplateChat(MuseGlimmerServingChat):",
    "class SelectedTemplateChat(MuseGlimmerServingChat):\n    default_reasoning_effort = None\n")
chat.write_text(source)
replace("glimmer.py", """    return serving.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=SelectedTemplateChat, worker_env=worker_env""",
"""    class ConfiguredChat(SelectedTemplateChat):
        default_reasoning_effort = settings.default_reasoning_effort

    return serving.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=ConfiguredChat, worker_env=worker_env""")
