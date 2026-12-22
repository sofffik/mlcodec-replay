# Security

## Supported versions

Fixes go into the latest version.

## Report a problem

Please do not describe a vulnerability in public. Open [an issue](https://github.com/sofffik/mlcodec-replay/issues) that only says that
you found a security problem and in which part. You will get a private way to send the details.

## What to know before opening a history

- Reading a history or a step file runs no code from it. NumPy archives are read with pickling disabled.
- The checksums find damage and mistakes. They do **not** protect from someone who changes a history on purpose.
- A history contains the model: its weights and optimizer state at every step. Share it as you would share the model.
- HTML reports contain metrics, branch names and tensor names, but no tensors.
- `mlcodec-replay ui` listens on `127.0.0.1`. Its address has a secret part. Anyone who has the address can read the history
  and create branches.
