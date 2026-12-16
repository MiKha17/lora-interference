# LoRA adapter interference

## Install

Python 3.10+, a CUDA-enabled PyTorch installation, and Hugging Face access.

```bash
pip install -r requirements.txt
python tests/test_math.py
```

## Run

Run from the project directory with Bash.

```bash
run=runs/v6
python run.py prepare --run "$run" --device cpu

for i in {0..11}; do
    python run.py features --run "$run" --index "$i"
done
for i in {0..5}; do
    python run.py heads --run "$run" --index "$i"
done
for stage in adapters pair ggn exact multi diagnostics; do
    for i in {0..23}; do
        python run.py "$stage" --run "$run" --index "$i"
    done
done

python run.py report --run "$run" --device cpu
```

Settings: `config.json`. Reuse the same configuration to resume a run. For a
different configuration, use a new run directory and pass `--config` to each
command.

Tables: `runs/v6/results/`. Figures: `runs/v6/figures/`.
