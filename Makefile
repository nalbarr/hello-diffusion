help:
	@echo make lint
	@echo make format
	@echo make run
	@echo make run-notebook
	@echo make run-jupyterlab
	@echo make install-ipykernel

lint:
	ruff check 

format:
	ruff format 

run:
	marimo run hello_diffusion.py

run-notebook:
	marimo edit hello_diffusion.py

run-jupyterlab:
	jupyter lab hello_diffusion.ipynb

install-ipykernel:
	python -m ipykernel install --user --name hello_diffusion --display-name "hello_diffusion"
