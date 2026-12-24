# Examples

Every program makes its own small network and data. Nothing is downloaded, no GPU is needed, and nothing stays on the disk. Install Replay first, see
[Getting started](../docs/getting-started.md#install), then run them from the main folder of the repository.

| Program | Shows | Expected end of the output |
| --- | --- | --- |
| `python examples/minimal.py` | Record ten steps, go back to step 4, return | `step 10 of 10 - same weights as after step 10: True` |
| `python examples/broken_run.py` | The learning rate becomes 100 times too high. Find the jump in the recorded losses, go back, train on, keep both runs | `both runs are kept: {'main': 150, 'old-rate': 150}` |
| `python examples/resume_after_crash.py` | Replay in an ordinary training script with a scheduler, clipping, dropout and shuffled data. The process is killed in step 17, and another one goes on | `the same bits: True` |

Each takes some seconds, most of them for loading PyTorch. The tests run all three on every change.

[Replay_Local.ipynb](Replay_Local.ipynb) is a longer notebook, in Russian: a bad update with an automatic retry, a search for settings, storage and recording in the background.
