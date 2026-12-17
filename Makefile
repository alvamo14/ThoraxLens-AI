# ThoraxLens-AI shortcuts (uv). On Windows run via Git Bash / WSL, or copy the commands.
.PHONY: setup test lint app export-kaggle clean

setup:            ## create .venv and install runtime + dev + app deps (CPU torch)
	uv sync --extra dev --extra app

test:             ## run the unit tests (synthetic data, no checkpoint required)
	uv run pytest

lint:             ## static checks
	uv run ruff check src tests app notebooks

app:              ## launch the Streamlit dashboard locally
	uv run streamlit run app/streamlit_app.py

export-kaggle:    ## print the Kaggle training script path (paste it into one Kaggle cell)
	@echo "Paste the contents of notebooks/train_kaggle.py into a Kaggle GPU notebook cell:"
	@echo "  $(CURDIR)/notebooks/train_kaggle.py"

clean:
	rm -rf .pytest_cache .ruff_cache build dist
