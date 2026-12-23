# Command line

The package installs the command `mlcodec-replay`. Only `demo` needs PyTorch.

| Command | What it does |
| --- | --- |
| `demo` | Train a small model and write an example history |
| `ui` | Serve a history on a local address |
| `verify` | Check every step of a branch. Exit code 1 if one is damaged |
| `dashboard` | Write a self-contained HTML report |
| `restore` | Write the state after one step as a NumPy archive |
| `recover` | Select the latest usable step, on a new branch if the tip is damaged |
| `storage` | Report the disk usage of a history |
| `events` | List the incidents that a training guard recorded |
| `compact` | Copy the last steps of a branch to a new history |

`mlcodec-replay COMMAND --help` lists the options.

## Inspect, recover and export

The examples use the history that `mlcodec-replay demo demo-history --output studio.html` writes.

```bash
mlcodec-replay verify demo-history --branch main
mlcodec-replay dashboard demo-history --output checked.html --verify --branch main
mlcodec-replay restore demo-history --branch main --step 32 --output state.npz
mlcodec-replay recover demo-history --branch main
```

- `verify` checks a branch without changing it. It prints JSON and exits
  with code 1 if any check fails. `dashboard --verify` includes
  verification in a fresh HTML report. Use a new filename for each export.
- `restore` exports a NumPy base for a specific step. Read it with
  `mlcodec_replay.load_base("state.npz")`. The archive contains optimizer
  tensors and weights. Keep the history directory for branches, group
  settings, metrics and optional training state.
- `recover` selects the latest usable step and can **create a recovery branch**.
  Use the reported branch name when restarting your trainer.

From Python you can inspect an existing run without a model.

```python
from mlcodec_replay import Replay

reader = Replay.open("demo-history", branch="main")
print(reader.metrics(step=32))
print([row for row in reader.verify() if not row["valid"]])
reader.dashboard("inspection.html", verify=True)
```

## Disk usage

```bash
mlcodec-replay storage run
mlcodec-replay events run
mlcodec-replay compact run --branch main --keep-last 20 --max-bytes 67108864 -o last-20
```

`disk_bytes` is the sum of the SQLite file and distinct object file lengths,
including orphaned objects. It excludes filesystem allocation slack, transient
journals and unrelated files. `raw_bytes` sums the uncompressed weights and
optimizer tensors once per unique recorded node, before deduplicating files.
For legacy rows without sizes Replay estimates this using 12 bytes per Adam
parameter or 4 bytes per SGD parameter and sets `estimated=true`.
`ratio` divides raw tensor bytes by disk bytes including the index and context.
Values below one mean that the history costs more space than those raw arrays.
`shared_nodes` counts nodes referenced by multiple branches. `hardlink_bytes`
counts duplicate object bytes avoided by hard links on the current filesystem.

---

Previous: [Dashboard](dashboard.md) · [All pages](README.md) · Next: [Training guard](guard.md)
