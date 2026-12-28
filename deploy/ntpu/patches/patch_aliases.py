"""Accept extra model names (model_aliases in config.toml) for the one loaded model.

Run after patch_reasoning.py and patch_responses.py, whose output this edits.
"""
from pathlib import Path
import sysconfig

root = Path(sysconfig.get_path("purelib")) / "muse_inference"

def replace(filename, old, new):
    path = root / filename
    source = path.read_text()
    if source.count(old) != 1 or "model_aliases" in source:
        raise RuntimeError(f"Review model alias patch for {filename}")
    updated = source.replace(old, new)
    compile(updated, str(path), "exec")
    path.write_text(updated)

replace("config.py", "    model_id: str\n",
        "    model_id: str\n    model_aliases: list[str] = Field(default_factory=list)\n")

# Rename before the server's exact model check, so replies report the main name.
replace("glimmer.py", """        default_reasoning_effort = settings.default_reasoning_effort

    return serving.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=ConfiguredChat, worker_env=worker_env
    )""", """        default_reasoning_effort = settings.default_reasoning_effort

        async def create(self, req, **kwargs):
            if req.model in settings.model_aliases:
                req = req.model_copy(update={"model": settings.model_id})
            return await super().create(req, **kwargs)

    app = serving.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=ConfiguredChat, worker_env=worker_env
    )
    app.state.model_id = settings.model_id
    app.state.model_aliases = settings.model_aliases
    return app""")

replace("_vendor/llm_server/server.py", """                ModelCard(
                    id=model_id,
                    context_length=_current_serving(app).max_context,
                )
""", """                ModelCard(
                    id=name,
                    context_length=_current_serving(app).max_context,
                )
                for name in dict.fromkeys(
                    (model_id, *getattr(app.state, "model_aliases", ()))
                )
""")

replace("muse_responses.py", "        # Fixed server-side URL.",
        """        if req["model"] in getattr(app.state, "model_aliases", ()):
            req["model"] = app.state.model_id
        # Fixed server-side URL.""")
