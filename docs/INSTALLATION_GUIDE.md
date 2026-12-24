# Installation Guide

## Requirements

- Python 3.10 or newer
- 4 GB RAM (the fingerprint matrix is loaded fully into memory)
- Internet access for the initial data download only

## Steps

```bash
git clone https://github.com/mohamedheshamn8-cyber/drug-discovery-ml.git
cd drug-discovery-ml

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## RDKit troubleshooting

RDKit is the one dependency that occasionally resists pip. If `pip install rdkit` fails:

```bash
conda create -n drugml python=3.10
conda activate drugml
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

## Verify the installation

```bash
python -c "import rdkit, sklearn, pandas; print('ok')"
pytest tests -q
```

Expected: `13 passed`.

## First run

```bash
python run_pipeline.py
```

The download phase is the slow one: roughly five seconds per 1,000 records from the public ChEMBL
API. It writes each page to disk as it arrives, so if it is interrupted, run the same command again
and it resumes where it stopped.

To shorten the first run, lower `data.max_records` in `configs/config.yaml` (for example to 3000).

## Run the dashboard

```bash
streamlit run app/streamlit_app.py
```

## Common problems

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: src` | running a module from inside `src/` | run from the project root with `python -m src...` |
| `FileNotFoundError: features` | featurization not run | run the featurization phase first |
| `FileNotFoundError: model` | training not run | run the training phase first |
| Empty raw CSV | API unreachable | check network access, then re-run the download |
