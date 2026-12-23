# Requests of coding agents

What Claude Code 2.1.347 and Codex 0.179.0 sent to a server on 21 December 2026, reduced. Both programs ran in a sandbox
without a network, with an empty home, a dummy key and a made-up project; a script answered in place of a model.

A file holds the method, path, query, headers and body of one request. Structure, names and order of the fields, names of the
tools, and the client's version are as sent. Every text of the clients is filler of the same length, the choices of an `enum`
are numbered, and ids are numbers, the same id with the same number within a conversation. Header values that say something
about the machine or the session read `(left out)`. Questions, answers and calls that can be read are the script's own.

| File | Request |
|---|---|
| `claude-code/first.json` | the first of a conversation: a `system` message follows the question |
| `claude-code/second-turn.json` | the same conversation after a call with reasoning, an answer with reasoning and a new question |
| `claude-code/tool-loaded.json` | another conversation, after `ToolSearch`: `CronList` stands among the tools, a `tool_reference` in the result |
| `claude-code/search.json` | the request of its own that `WebSearch` makes, with a tool only a server could run |
| `codex/first.json` | the first of a conversation: base prompt as a `developer` message, `namespace` tools, `web_search` |
| `codex/second-turn.json` | the same conversation after a call with reasoning, an answer with reasoning and a new question |
| `codex/custom-tool.json` | a model name Codex knows (`gpt-5.5`): `apply_patch` as a `custom` tool, its call and result, `tool_search` |
