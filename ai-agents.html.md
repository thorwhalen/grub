# For AI agents

`grub` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `grub-extend`

Use when extending or customizing grub — plugging in a custom embedding function or provider (OpenAI, Cohere, Voyage, a local model), writing a new search backend, adding a source adapter, or tuning the tokenizer / TF-IDF parameters. Triggers on “use OpenAI embeddings with grub”, “custom embeddings for grub”, “add a backend to grub”, “grub custom source”, “make grub search ”.

Source: [`.claude/skills/grub-extend`](https://github.com/thorwhalen/grub/tree/HEAD/.claude/skills/grub-extend).

### `grub-search`

Use when searching a body of text with grub — pointing it at a folder, a codebase, a Python module/package, a set of docs, a website, or a list of strings, then querying it. Triggers on “search my docs/code/notes”, “find where X is mentioned”, “build a search index”, “which file talks about Y”, “semantic search over these files”, “grub search”, or running the grub CLI.

Source: [`.claude/skills/grub-search`](https://github.com/thorwhalen/grub/tree/HEAD/.claude/skills/grub-search).

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/grub/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`grub.md`](https://thorwhalen.github.io/grub/grub.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/grub/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)
