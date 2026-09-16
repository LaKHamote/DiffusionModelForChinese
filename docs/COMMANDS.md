# Commands

## Install

`uv sync`

## Tests

`uv run pytest`

## Dry run

`uv run -m scripts.train CONFIG --dry-run`

## Train

`uv run -m scripts.train CONFIG --run-dir RUN_DIR`

Resume with:
`--resume CHECKPOINT`

## Evaluate

`uv run -m scripts.evaluate CHECKPOINT`

Common options:

* `--split valid|test`
* `--show-examples N`
* `--generation-steps N`
* `--batch-size N`

## Infer

### Complete

`uv run -m scripts.infer CHECKPOINT complete "EXPRESSION"`

Common options:

* `--file FILE`
* `--t VALUE`
* `--top-k N`
* `--strategy argmax|sample`
* `--seed N`

### Generate

`uv run -m scripts.infer CHECKPOINT generate --length N`

Common options:

* `--samples N`
* `--steps N`
* `--seed N`
* `--trace`
* `--trace-every N`

### Infill

```Python
uv run -m scripts.infer runs/RUN_NAME/checkpoint.pt infill "MH / < 很 , MASK >"
uv run -m scripts.infer runs/RUN_NAME/checkpoint.pt infill "MH / < 很 , MASK >" --samples 5 --steps 50
```

## Help

`uv run -m scripts.train --help`

`uv run -m scripts.evaluate --help`

`uv run -m scripts.infer --help`
