PYTHON ?= python3

.PHONY: test figures factorial clean

test:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) scripts/test_3tier_suite.py

figures:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) scripts/generate_science_figures.py

factorial:
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) scripts/run_model_factorial_audits.py

clean:
	rm -rf build figures scripts/__pycache__
