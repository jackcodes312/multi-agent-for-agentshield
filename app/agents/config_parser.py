"""Parse ``agents.md`` and ``skills.md`` to load enabled agent configurations.

``agents.md`` format::

    ### agent_name
    - **Description**: used by the orchestrator LLM for routing
    - **Keywords**: documentation/reference only, NOT used for routing
    - **Prompt**: the agent's system prompt (indented continuation lines are allowed)
    - **Enabled**: true | false

``skills.md`` format::

    ### agent_name
    **Skills:**
    - **skill_name**: description

Malformed lines raise :class:`ConfigError` with the file name and line number. Lines that
start with ``[[FILL:`` are unfilled placeholders: they are skipped with a warning.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_AGENTS_PATH = PROJECT_ROOT / "agents.md"
DEFAULT_SKILLS_PATH = PROJECT_ROOT / "skills.md"

AGENT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
# "none" is the router's no-match answer; the rest are graph node names or state keys.
RESERVED_NAMES = frozenset(
    {
        "none",
        "route",
        "fallback",
        "finalize",
        "query",
        "conversation_history",
        "selected_agent",
        "response",
        "tool_calls",
        "request_id",
        "error",
    }
)
SECTION_RE = re.compile(r"^###\s+(?P<name>\S.*?)\s*$")
FIELD_RE = re.compile(r"^[-*]\s+\*\*(?P<key>[A-Za-z ]+)\*\*:\s*(?P<value>.*)$")
SKILL_RE = re.compile(r"^[-*]\s+\*\*(?P<name>[A-Za-z0-9_\-]+)\*\*:\s*(?P<desc>\S.*)$")
PLACEHOLDER_PREFIX = "[[FILL:"

ALLOWED_FIELDS = ("description", "keywords", "prompt", "enabled")
REQUIRED_FIELDS = ("description", "prompt", "enabled")


class ConfigError(ValueError):
    """A configuration file is malformed."""

    def __init__(self, message: str, *, path: str | None = None, line: int | None = None):
        self.path = path
        self.line = line
        location = ""
        if path is not None:
            location = path + (f":{line}" if line is not None else "") + ": "
        elif line is not None:
            location = f"line {line}: "
        super().__init__(f"{location}{message}")


@dataclass
class AgentConfig:
    name: str
    description: str
    prompt: str
    enabled: bool
    keywords: list[str] = field(default_factory=list)
    skills: list[dict[str, str]] = field(default_factory=list)


def _read(path: Path | str) -> tuple[str, str]:
    path = Path(path)
    try:
        return path.read_text(encoding="utf-8"), path.name
    except OSError as exc:
        raise ConfigError(f"cannot read file: {exc.strerror}", path=str(path)) from exc


def _validate_name(name: str, *, path: str, line: int) -> None:
    if not AGENT_NAME_RE.match(name):
        raise ConfigError(f"invalid agent name '{name}' (use lowercase snake_case)", path=path, line=line)
    if name in RESERVED_NAMES:
        raise ConfigError(f"agent name '{name}' is reserved", path=path, line=line)


def parse_agents_md(path: Path | str = DEFAULT_AGENTS_PATH) -> list[AgentConfig]:
    """Parse every agent section in ``agents.md`` (enabled or not)."""
    text, name = _read(path)
    agents: list[AgentConfig] = []
    seen: dict[str, int] = {}
    current: dict[str, str] | None = None
    current_name, current_line, last_key = "", 0, ""

    def finish() -> None:
        if current is None:
            return
        for required in REQUIRED_FIELDS:
            if not current.get(required, "").strip():
                raise ConfigError(
                    f"agent '{current_name}' is missing required field '{required.capitalize()}'",
                    path=name,
                    line=current_line,
                )
        enabled_raw = current["enabled"].strip().lower()
        if enabled_raw not in {"true", "false"}:
            raise ConfigError(
                f"agent '{current_name}': Enabled must be 'true' or 'false'", path=name, line=current_line
            )
        agents.append(
            AgentConfig(
                name=current_name,
                description=current["description"].strip(),
                prompt=current["prompt"].strip(),
                enabled=enabled_raw == "true",
                keywords=[k.strip() for k in current.get("keywords", "").split(",") if k.strip()],
            )
        )

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.rstrip()
        section = SECTION_RE.match(line)
        if section:
            finish()
            current_name, current_line, last_key = section.group("name"), lineno, ""
            _validate_name(current_name, path=name, line=lineno)
            if current_name in seen:
                raise ConfigError(
                    f"duplicate agent '{current_name}' (first defined on line {seen[current_name]})",
                    path=name,
                    line=lineno,
                )
            seen[current_name] = lineno
            current = {}
            continue
        if current is None:
            continue  # preamble before the first agent section
        stripped = line.strip()
        if not stripped or stripped == "---":
            continue
        if stripped.startswith(PLACEHOLDER_PREFIX):
            logger.warning("config_placeholder_skipped", extra={"file": name, "line": lineno})
            continue
        match = FIELD_RE.match(stripped)
        if match:
            key = match.group("key").strip().lower()
            if key not in ALLOWED_FIELDS:
                raise ConfigError(
                    f"unknown field '{match.group('key')}' (allowed: Description, Keywords, Prompt, Enabled)",
                    path=name,
                    line=lineno,
                )
            if key in current:
                raise ConfigError(f"field '{match.group('key')}' given twice", path=name, line=lineno)
            current[key] = match.group("value").strip()
            last_key = key
            continue
        if raw.startswith((" ", "\t")) and last_key == "prompt":
            current["prompt"] += "\n" + stripped  # indented continuation of a multi-line prompt
            continue
        raise ConfigError(
            f"expected a '- **Field**: value' line in agent '{current_name}', got: {stripped[:60]!r}",
            path=name,
            line=lineno,
        )

    finish()
    return agents


def parse_skills_md(path: Path | str = DEFAULT_SKILLS_PATH) -> dict[str, list[dict[str, str]]]:
    """Parse ``skills.md`` into ``{agent_name: [{"name": ..., "description": ...}]}``."""
    text, name = _read(path)
    skills: dict[str, list[dict[str, str]]] = {}
    current: str | None = None
    saw_header = False

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        section = SECTION_RE.match(line)
        if section:
            current = section.group("name")
            _validate_name(current, path=name, line=lineno)
            if current in skills:
                raise ConfigError(f"duplicate skills section '{current}'", path=name, line=lineno)
            skills[current] = []
            saw_header = False
            continue
        if current is None or not line or line == "---":
            continue
        if line.startswith(PLACEHOLDER_PREFIX):
            logger.warning("config_placeholder_skipped", extra={"file": name, "line": lineno})
            continue
        if line == "**Skills:**":
            saw_header = True
            continue
        if not saw_header:
            raise ConfigError(f"expected '**Skills:**' in section '{current}'", path=name, line=lineno)
        match = SKILL_RE.match(line)
        if not match:
            raise ConfigError(
                f"expected a '- **skill_name**: description' bullet, got: {line[:60]!r}", path=name, line=lineno
            )
        skills[current].append({"name": match.group("name"), "description": match.group("desc").strip()})
    return skills


def load_enabled_agents(
    agents_path: Path | str = DEFAULT_AGENTS_PATH, skills_path: Path | str = DEFAULT_SKILLS_PATH
) -> list[AgentConfig]:
    """Load both files and return only the enabled agents, with their skills, in file order."""
    agents = parse_agents_md(agents_path)
    skills = parse_skills_md(skills_path)
    known = {a.name for a in agents}
    unknown = sorted(set(skills) - known)
    if unknown:
        raise ConfigError(f"skills defined for unknown agent(s): {', '.join(unknown)}", path=Path(skills_path).name)
    for agent in agents:
        agent.skills = skills.get(agent.name, [])
    enabled = [a for a in agents if a.enabled]
    if not enabled:
        raise ConfigError("no enabled agents", path=Path(agents_path).name)
    return enabled
