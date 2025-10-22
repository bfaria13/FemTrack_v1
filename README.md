FemTrack
========

This repository contains a first code version for the core of the system and the Agentic AI behind the analysis.
Obs.: It still requeres debbug and tests to validate conections with external data exports.


Execution
------------

You can execute running:

```pwsh
poetry run main.py
```

Installation
------------

You can install dependencies with either Poetry (recommended) or pip into a virtual environment.

Poetry (recommended):

1. Install Poetry: https://python-poetry.org/docs/#installation
2. Run:

```pwsh
poetry install
```

This will create a virtual environment and install packages from `pyproject.toml`.

Using pip + venv (Windows PowerShell):

Run the included installer script which creates a venv and installs `requirements.txt`:

```pwsh
.
\scripts\install.ps1
```

Manual venv and pip:

```pwsh
python -m venv .venv
. .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Troubleshooting
---------------
- If you need Tesseract OCR runtime, install Tesseract separately for your platform (https://github.com/tesseract-ocr/tesseract).
- For PyMuPDF, ensure you have a supported wheel for your Python version.