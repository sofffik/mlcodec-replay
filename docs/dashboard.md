# Dashboard

Replay Studio shows a history in the browser. Its interface is in Russian.

## Try it with the demo

With PyTorch installed, give the CPU demo a new or empty history directory.
It trains a small regression model on synthetic electricity demand, rebuilds
the model at step 23 and checks its restored parameters, BatchNorm buffers
and Torch CPU random state. It continues to step 40, compares six AdamW
configurations from step 32 and checks the winning branch at step 52.

```bash
mlcodec-replay demo demo-history --output studio.html
```

For the same demo with adaptive compression, run
`mlcodec-replay demo adaptive-history --level adaptive -o adaptive.html`.

For the 1.1 scenario, use a second new directory. This experiment injects one
infinite gradient on a separate branch, retries with a lower learning rate,
then samples six configurations from twelve using Bayesian search. Intermediate
scores can stop weak candidates before they reach the target horizon.

```bash
mlcodec-replay demo advanced-history --advanced -o advanced.html
mlcodec-replay ui advanced-history --open
```

Open `studio.html` or `advanced.html` directly in a browser. The self-contained report works
offline. Browse metrics, compare trial scores and inspect checkpoint sizes
at export time. The report includes branch names and omits model tensors.
To inspect a growing run or create a branch from the browser, start the
local interface.

```bash
mlcodec-replay ui demo-history --port 0 --open
```

The server chooses a free port on `127.0.0.1`. Keep the printed URL private.
Anyone with access to it can inspect this history, compare steps, export
tensors, create branches and recover a damaged tip on a new branch. These operations leave the trainer's selected
step alone. Stop the server with Ctrl+C. Training and optimizer searches run
in your Python process.

## Reports and live sessions

The Russian-language dashboard works with existing Replay histories. The local
server and the HTML report use the same controls for browsing branches, metrics,
experiments and events. A fresh installation can generate a demo with PyTorch.

```bash
mlcodec-replay demo demo-history --advanced --level adaptive --output studio.html
mlcodec-replay ui demo-history --open
```

To read an existing history without PyTorch, use the standalone CLI.

```bash
mlcodec-replay dashboard demo-history --branch main --output checked.html --verify
```

The offline file contains scalar metrics, branch and tensor names, optimizer
search settings, validation scores, incident summaries and aggregate changes
per tensor. It contains no parameter arrays or raw training context. Review
the labels and metrics before sharing a report.

For an adaptive history the model subtitle reads **Адаптивное сжатие**.
Choose **Проверить историю** or export a dashboard with `--verify`. Move the
slider to a recorded update to see the storage used by each encoding in the
step card. **Точный прогноз** and **Без изменений** count state tensors and
show the size of their checksums. The full step also includes its header.
Full checkpoints have no per-stream breakdown.

## Inspect a training update

1. Pick a branch in **Дерево веток**. Lines split at the last matching
   sequence of immutable node IDs. Equal weights written separately are distinct
   records. The tree describes shared history. If several branches use the same
   prefix, their creation order cannot always be reconstructed.
2. Choose a second branch in **Динамика по шагам** and move the slider. The
   readout subtracts the comparison value from the active value at the same
   absolute step. A missing observation is left blank. The plotted range follows
   the active branch.
3. In a live session, choose **Сравнить**, select the second branch and step,
   then **Сравнить веса**. The heatmap in **Изменения по слоям** updates with
   the comparison. Filter by tensor name or switch between weights and the
   optimizer components present in that pair.
4. Open **Журнал аномалий** for recorded training guard decisions. Select the
   saved destination step to inspect it if that step is still retained. Ordinary
   training without a guard does not generate incident records.

The heatmap counts exact bit changes, including signed zeros. Each row is one
named tensor. Its first colored cell uses the fraction changed in that row.
Mean and maximum absolute differences are normalized separately by column.
Absolute differences omit non-finite pairs. A component absent on one side
counts as entirely changed and has no numeric difference.

An offline report fixes this heatmap at export time. It compares the selected
step with the preceding update on that branch. To export a different pair,
select a different cursor before writing the report.

```python
from mlcodec_replay import Replay

reader = Replay.open("demo-history")
reader.restore(32)
reader.dashboard("step32.html", verify=True)
```

The initial state has no preceding update. A missing or unreadable pair leaves
the heatmap empty. Verification reuses the decoded states for the comparison.
Without verification the export reads only the selected pair and its required
predecessors. Opening the live page reads metadata until a comparison or
verification is requested.

## Understand the totals

- **Подбор параметров** groups trials by search. The updates column shows
  completed versus planned updates. Pruned and unscored trials remain visible
  and cannot win the ranking. Trials are compared within one study.
- **Хранение истории** compares the raw bytes of full weight and optimizer
  snapshots for unique states with the complete index and object storage.
  Context, search results and other metadata add to the size on disk. A ratio
  below one means the history takes more space than the raw baseline.
  Historical runs lacking raw byte counts are labeled as estimates. Shared
  branch prefixes count once, and hard-linked payloads count once per inode.

Keep the printed loopback URL private. Only explicit actions create a branch,
recover a damaged tip or export an NPZ. Browsing and comparing steps leave
the training model and its selected branch untouched.

---

Previous: [Resuming](resuming.md) · [All pages](README.md) · Next: [Command line](command-line.md)
