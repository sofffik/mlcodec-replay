## What changes, and why

<!-- One or two sentences. Link the issue if there is one. -->

## How it was checked

<!-- The commands you ran and their result. For a change of speed or size: the script and the raw log. -->

## Checklist

- [ ] The change was discussed in an issue first, if it is more than a small fix.
- [ ] `python -m pytest -q tests` passes. State here whether the GPU tests ran or were skipped.
- [ ] Histories written by earlier versions still read, and `tests/test_format_frozen.py` is unchanged.
- [ ] New behaviour has a test, and the documentation describes it.
- [ ] `python tools/api_docs.py` was run after a change of a public function.
- [ ] I agree to the terms for contributions in [CONTRIBUTING.md](https://github.com/sofffik/mlcodec-replay/blob/main/CONTRIBUTING.md#change-the-code).
