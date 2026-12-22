# Nadir plugin for Claude Code and skill for Codex

Lets an agent process drone flights with Nadir through its MCP server. Requires the `nadir` command
on the PATH (`uv tool install git+https://github.com/reliasdomi/nadir`; the Windows app installer
also adds it). Check with `nadir --version`.

## Claude Code

```bash
claude plugin marketplace add reliasdomi/nadir     # or a local clone: claude plugin marketplace add ./nadir
claude plugin install nadir@nadir
```

For one session without installing: `claude --plugin-dir path/to/nadir/plugin`.
The plugin brings the `nadir` skill and registers the MCP server (`nadir mcp`).

## Codex

```bash
mkdir -p ~/.codex/skills && cp -r plugin/skills/nadir ~/.codex/skills/
codex mcp add nadir -- nadir mcp
```
