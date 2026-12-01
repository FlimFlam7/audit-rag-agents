# evalkit: shape versus meaning

A small evaluation runner for your own Project 2 system. Standard library Python 3.9 or later; nothing to install.

The runner grades every case twice:

- **Shape**: the output has the right form. It parsed, the fields exist, the exit code was right, the file was written.
- **Meaning**: the output is actually right. The value is correct, the status says "missing" when nothing was found, the mesh is not a sliver.

It reports both pass rates with Wilson 95 percent intervals. The difference between them is the number of outputs that look fine and are wrong.

## Try the demo first

```
python evalkit.py run
```

The demo system (`demo/demo_system.py`) reads a sensor log line and returns JSON. It validates its input and never returns malformed output, and it is still wrong on four of twelve cases. Expected result:

```
Shape pass:   12/12 (100%, 95% CI 76 to 100%)
Meaning pass: 8/12 (67%, 95% CI 39 to 86%)
Valid but wrong (shape pass, meaning fail): 4
  tag edge:        meaning pass 1/5 (20%, 95% CI 4 to 62%)
  tag normal:      meaning pass 7/7 (100%, 95% CI 65 to 100%)
```

Notice the last line. A test set made only of normal inputs would have reported a perfect system.

On some machines the command is `python3`; change it in `eval.json` if so.

## Use it on your own system

1. Copy `template/` to a folder in your own repository.
2. Write `cases.jsonl` **before you run anything**. Each case needs an `id`, `tags`, `input`, a one-sentence `criteria` written in plain words, and checks. At least ten cases, and at least three tagged `edge`.
3. Give every case at least one `meaning` check. The runner warns about any case that only checks shape.
4. Set `command` in `eval.json` to run your system on one input. Use `{input}` for a string argument or `{input_file}` if your system reads a file. If your system cannot be run from a command line (a GUI, a notebook, a cluster job), produce the outputs yourself and give each case an `output_file` instead of an `input`.
5. Run `python evalkit.py run --config path/to/your/eval.json`. Commit the `runs/<timestamp>/` folder it writes.

## Check types

| Type | Level you would usually give it | Fields |
|---|---|---|
| `exit_code` | shape | `equals` |
| `json_valid` | shape | none |
| `json_field` | either | `path` plus one of `equals` (with `tol` for numbers), `in`, `present` |
| `range` | meaning | `path`, `min`, `max` |
| `regex`, `not_regex` | either | `pattern`, matched against stdout |
| `file_exists`, `file_size` | shape or meaning | `path`, `min_bytes`, `max_bytes` |
| `python` | meaning | `fn`, a function in your `checks_module` returning `(ok, message)` |

A `json_field` check with `equals` is a reference check: you wrote down the right answer. A `range` or `python` check is often a property check: no exact answer, but some answers are impossible. The demo shows why you need both. The plausibility check catches the Kelvin error and misses the Fahrenheit one.

## Comparing an LLM judge with your own labels

If you try an LLM as a judge, first label your cases yourself (`id,label` CSV, labels `pass` or `fail`), then have the judge label the same cases, then:

```
python evalkit.py agree my_labels.csv judge_labels.csv
```

It prints raw agreement with an interval, Cohen's kappa, a confusion table, and the cases where you disagree. `demo/example_judge_labels.csv` is a hand-made example of a judge that accepts fluent wrong answers; its kappa against the demo labels is 0.40. Do not trust a judge you have not compared with your own labels.
