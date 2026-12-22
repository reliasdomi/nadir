# Agent sessions

Sessions of AI agents driving Nadir. Edited for publication: screenshots and images omitted, home paths
replaced by `/home/user`, the job token blanked, and the events of the author's own setup (hooks, installed commands, account limits)
removed. Every message, tool call and result of the agents is kept.

- [`aukerman_mcp_session.md`](aukerman_mcp_session.md): Claude Code with no built-in tools processes the
  77-photo aukerman flight only through the MCP server and writes a correct quality report.
- [`garfield_skill_session.jsonl`](garfield_skill_session.jsonl): a fresh agent with only the plugin
  (`plugin/`) processes the multispectral garfield flight and delivers NDVI and the report.
- [`aukerman_computer_use_session.jsonl`](aukerman_computer_use_session.jsonl): an agent with only
  computer use (screenshots, mouse, keyboard on a remote Linux desktop; no terminal, no MCP) installs the
  AppImage, processes aukerman, marks 4 GCPs in the GUI and reads report.html: 20/20 checks, 0.961 px,
  GCP RMSE 0.064 m. Prompt: [`computer_use_prompt.txt`](computer_use_prompt.txt).

Reproduce the MCP session (from an empty folder; `mcp.json` = `{"mcpServers": {"nadir": {"command": "nadir", "args": ["mcp"]}}}`):

```bash
claude -p "$(cat prompt.txt)" --mcp-config mcp.json --strict-mcp-config --tools "" \
  --allowedTools "mcp__nadir__*" --setting-sources "" --output-format stream-json --verbose > session.jsonl
```

Reproduce the computer-use session (desktop from `packaging/desktop-test`, noVNC on port 6080):

```bash
claude -p "$(cat computer_use_prompt.txt)" --chrome --tools "" --strict-mcp-config --mcp-config none.json \
  --disallowedTools "mcp__claude-in-chrome__read_page,mcp__claude-in-chrome__find,mcp__claude-in-chrome__form_input,mcp__claude-in-chrome__javascript_tool,mcp__claude-in-chrome__get_page_text" \
  --output-format stream-json --verbose > session.jsonl
```
