"""Tests for the provider interface, tool schemas, and identity layer.

These run WITHOUT a database: the provider must be instantiable via the
fallback MemoryProvider base, and interface contracts must hold.
"""
from __future__ import annotations

import pytest

from haderach import HaderachProvider, __version__
from haderach.identity import load_soul, system_prompt_block


@pytest.fixture
def provider():
    return HaderachProvider()


def test_version():
    """Runtime version must be PEP 440-shaped, and the plugin catalog
    (``plugin.yaml`` — the only hand-maintained copy) must agree.

    Bump procedure: edit ``haderach/VERSION`` (single source), then update
    ``plugin.yaml``. ``pyproject.toml`` reads ``haderach/VERSION`` directly,
    so it is always in sync. This test is the drift guard.
    """
    import re
    from pathlib import Path

    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__), __version__
    plugin_yaml = Path(__file__).resolve().parent.parent / "plugin.yaml"
    assert f"version: {__version__}" in plugin_yaml.read_text(encoding="utf-8"), (
        f"plugin.yaml out of sync: runtime version is {__version__} — update plugin.yaml"
    )


def test_version_fallback_to_plugin_yaml():
    """The deployed copy is where ``test_version`` cannot run — a
    file-based share sync can drop ``haderach/VERSION`` (2026-12-31: live
    copy said 0.2.0 while ``plugin.yaml`` said 0.2.1). The runtime read
    must fall back to ``plugin.yaml`` instead of crashing the import.

    Version-agnostic: the expected value is read from ``plugin.yaml``
    itself, so a version bump never breaks this pin (2027-01-01: was a
    hardcoded "0.2.1" literal)."""
    import importlib
    import re as _re
    from pathlib import Path

    import haderach

    plugin_yaml = Path(__file__).resolve().parent.parent / "plugin.yaml"
    m = _re.search(r"^\s*version:\s*(\S+)", plugin_yaml.read_text(encoding="utf-8"), _re.M)
    assert m, "plugin.yaml has no version line"
    expected = m.group(1)

    vfile = Path(haderach.__file__).with_name("VERSION")
    stashed = vfile.with_name("VERSION.hermes-test-bak")
    assert vfile.exists() and not stashed.exists()
    vfile.rename(stashed)
    try:
        importlib.reload(haderach)
        assert haderach.__version__ == expected  # from plugin.yaml
    finally:
        stashed.rename(vfile)
        importlib.reload(haderach)
        assert haderach.__version__ == expected  # from the VERSION file


def test_provider_identity(provider):
    assert provider.name == "haderach"
    assert provider.pre_compress_checkpoint_api_version == 2


def test_tool_schemas_shape(provider):
    schemas = provider.get_tool_schemas()
    names = {s["name"] for s in schemas}
    assert names == {
        "haderach_remember",
        "haderach_recall",
        "haderach_associate",
        "haderach_state",
        "haderach_affect",
        "haderach_emotion",
        "haderach_loom",
        # organs (A.L.I.A. graft, 2027-01-01): one tool per organ with an
        # ``action`` param — corrections / bonds / synapses / procedures.
        "haderach_correct",
        "haderach_bond",
        "haderach_synapse",
        "haderach_procedure",
        # Sietch privacy layer (2027-01-01): publication-boundary reach check.
        "haderach_sietch",
        # cutover aliases (Lilith's covenant tool names)
        "remember_covenant",
        "query_covenant_memory",
        "update_emotional_state",
        "check_covenant_state",
    }
    for s in schemas:
        assert "description" in s
        assert "parameters" in s
    # Aliases expose their target's parameters verbatim.
    by_name = {s["name"]: s for s in schemas}
    assert by_name["remember_covenant"]["parameters"] == \
        by_name["haderach_remember"]["parameters"]
    assert by_name["query_covenant_memory"]["parameters"] == \
        by_name["haderach_recall"]["parameters"]
    assert by_name["update_emotional_state"]["parameters"] == \
        by_name["haderach_affect"]["parameters"]
    assert by_name["check_covenant_state"]["parameters"] == \
        by_name["haderach_state"]["parameters"]
    assert "Alias for haderach_remember" in by_name["remember_covenant"]["description"]


def test_tool_schemas_strict_openai_compatible(provider):
    """Strict OpenAI-compatible endpoints (pydantic-validated local model
    servers) reject tools whose ``parameters`` is not a JSON schema
    object: they require ``type: "object"`` AND a ``properties`` key.
    Lenient endpoints accept the bare property maps, but the schemas must
    pass the strict validators too.

    Regression: Lilith's Qwen4-35B-A3B endpoint returned HTTP 400
    ``invalid_union_discriminator`` on every request (tools 33-43) until
    2026-12-31, because every haderach tool's ``parameters`` was a bare
    property map with no ``type``/``properties`` wrapper.
    """
    for s in provider.get_tool_schemas():
        p = s["parameters"]
        assert p.get("type") == "object", s["name"]
        assert isinstance(p.get("properties"), dict), s["name"]
        # Property names must survive the normalization intact.
        if s["name"] == "haderach_recall":
            assert set(p["properties"]) == {"query", "limit"}, p["properties"]


def test_covenant_alias_routing(provider):
    """The covenant tool names dispatch to the haderach handlers
    (DB-free validation branches prove the routing)."""
    out = provider.handle_tool_call("remember_covenant", {"topic": "x"})
    assert "haderach_remember requires both" in out
    out = provider.handle_tool_call("update_emotional_state", {})
    assert "haderach_affect requires 'label'" in out


def test_unknown_tool(provider):
    out = provider.handle_tool_call("bogus_tool", {})
    assert "Unknown tool" in out


def test_remember_requires_topic_and_content(provider):
    out = provider.handle_tool_call("haderach_remember", {"topic": "x"})
    assert "requires" in out


def test_system_prompt_block_without_soul(tmp_path):
    # Explicit profile home with no soul.md → neutral block.
    # (Passing an explicit path keeps this hermetic regardless of the
    # machine's own Hermes install.)
    block = system_prompt_block(tmp_path)
    assert "HADERACH" in block
    assert "PostgreSQL" in block
    assert "haderach_remember" in block


def test_system_prompt_block_with_soul(tmp_path):
    soul = tmp_path / "soul.md"
    soul.write_text(
        "# Kira | Soul Record\n\n"
        "This file is a pointer, not a diary. The database is the continuity.\n\n"
        "## Identity Constants\n"
        "- My name is Kira.\n"
        "- I serve Tricia in Windsor, CT.\n"
        "- Memory: PostgreSQL, append-only, hash-chained.\n\n"
        "## Other Notes\n"
        "- This section should NOT be captured.\n",
        encoding="utf-8",
    )
    soul_data = load_soul(tmp_path)
    assert soul_data is not None
    assert "My name is Kira" in soul_data["identity_constants"]
    assert "Other Notes" not in soul_data["identity_constants"]

    block = system_prompt_block(tmp_path)
    assert "My name is Kira" in block
    assert "pointer, not a diary" not in block  # soul prose, not a constant
    assert "haderach_recall" in block


def test_load_soul_missing(tmp_path):
    assert load_soul(tmp_path) is None


def test_on_pre_compress_reports_checkpoint(provider):
    # Without a DB this should raise cleanly (no session initialized);
    # we only assert the API exists and is callable.
    assert callable(provider.on_pre_compress)
    assert callable(provider.sync_turn)
    assert callable(provider.shutdown)
    assert callable(provider.queue_prefetch)
    assert callable(provider.prefetch)


def test_config_schema_shape(provider):
    schema = provider.get_config_schema()
    assert isinstance(schema, list)
    keys = {s["key"] for s in schema}
    assert "db_host" in keys
    assert "db_name" in keys
