# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| fee, seed | saved | They define the shop and the random streams. On `--resume` they must be given again and must match. |
| alpha, half-life, epsilon | saved | The learning settings. On `--resume` the saved values are used; if given, they must match. |
| days_trained | saved | `evaluate` reports the total over all sessions. |
| Q table (11 x 11, `-inf` for orders that do not fit) | saved | This is what the agent learned. |
| visits (11 x 11) | saved | The step size is `alpha / (1 + visits / half_life)`, so without the counts the next update would use the wrong step. |
| shop state: stock, day of the 100-day episode, demand generator | saved (`env.get_state()`) | The next demand and the reset after day 100 depend on it. The current stock is inside it, so I do not save it twice. |
| agent generator (exploration) | saved (`bit_generator.state`) | It decides when the agent explores and which random order it takes. |
| format version, checksum | saved | To refuse a file of another version or a damaged file. |
| legal mask, shop parameters | recomputed from the fee | Cheap and always the same for a fee. |
| greedy policy, score, optimum, regret, q_sha256 | recomputed by `evaluate` | They follow from Q and the fee. Value iteration for the optimum takes well under a second. |

**Why not save only fee, seed and days and replay them?** Replaying would work today, because the
program is deterministic, but:

- it costs time that grows with every session: to continue after N days, the program would run
  all N days again before the new ones. The task also forbids it ("Resuming must not replay the
  earlier days");
- it is fragile: if numpy changes its random stream, or the learner code or `lab08_core.py`
  changes, the replay silently produces a different table, and nothing tells you. A checkpoint
  keeps the exact numbers that were learned.

My check that resuming works: `train --days 1234`, then `--resume` for 1766 more days, gives
`q_sha256 = 7ba4d3f10e3250808d26b1323c509b17a1c73004ff97d697396378ea142c11fb`, the same as one
run of 3000 days (fee 200, seed 1). The tests check five other splits, including 100 + 100
(the cut at the end of an episode).

## 2. Tools and storage

- **Checkpoint format: JSON** (with a format version and a sha256 checksum).
  Alternative: `pickle` or numpy `.npz`. JSON writes floats so that they read back exactly,
  writes `-inf` as `-Infinity`, and the generator states are plain dicts of integers, so
  everything fits. The file can be opened and read. `pickle` can run code when a file is
  loaded and breaks when the class changes; `.npz` cannot hold the generator dicts easily.
- **Command line library: argparse** (standard library).
  Alternative: `click` or `typer`. argparse has sub-commands, required options and my own
  range checks, and on a bad argument it prints a message and exits with code 2. It needs no
  extra dependency.
- **Test tool: pytest.**
  Alternative: `unittest`. pytest needs less code, `parametrize` runs one test on many cases
  (5 splits, 10 bad arguments), and `tmp_path` gives each test its own folder.
- **Dependency pinning: `requirements.txt` with exact `==` versions.**
  Alternative: `uv` with `uv.lock`. pip is already part of Python. On my Windows computer the
  application policy blocks small helper `.exe` files (even `pip.exe`), so I run everything
  as `python -m ...`; a separate tool like `uv` would add one more program to install.
- **CI: GitHub Actions.**
  Alternative: no CI, only local tests. The repository is on GitHub and Actions is free for a
  public repository. The workflow installs the pinned versions on Python 3.12, runs
  `python -m pytest` and a short train / resume / evaluate run on every push and pull request.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint missing | exit 1, `error: checkpoint not found`, `--out` not written | `test_missing_checkpoint` |
| checkpoint truncated | exit 1, `error: checkpoint is damaged` | `test_truncated_checkpoint` |
| a number in the checkpoint changed | exit 1, checksum does not match | `test_changed_number_in_checkpoint` |
| file is not JSON | exit 1, damaged | `test_not_json_at_all` |
| unknown format version | exit 1, says which version it reads | `test_unknown_format_version` |
| argument missing or out of range | exit 2, argparse message on stderr | `test_bad_arguments` |
| resume settings do not match | exit 1, names the setting, `--out` not written | `test_resume_mismatch`, `test_mismatch_does_not_touch_checkpoint` |

No case shows a Python traceback (every test checks this). The checkpoint is written to a
temporary file first and renamed at the end, so an error never leaves half a file at `--out`.

**A failure I do not handle:** a checkpoint that someone edited by hand and then gave a new,
correct checksum, with impossible values (for example negative visit counts). The program
would load it and train on it. Handling it would need a range check of every field after
loading.

## 4. AI-use declaration

I used Claude (Anthropic). Claude explained the assignment and the parts of lab08_core.py that matter for resuming, and it wrote the code of shoplearn/training.py, shoplearn/checkpoint.py, shoplearn/cli.py and shoplearn/__main__.py, the tests in tests/, pytest.ini and the CI workflow. I did the rest myself: I ran every check and command on my own computer (the Lab 07 checks, Trainer against run_q_learning, 1234 + 1766 days against 3000 days, the error cases, 34 tests), I made the commits, the branch and the pull request, and I checked that CI passes. I also checked that every number in them comes from the output of python -m shoplearn on my computer.
