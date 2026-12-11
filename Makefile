CXX ?= g++
PYTHON ?= python3
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  SHLIB_FLAGS := -dynamiclib
else
  SHLIB_FLAGS := -shared
endif

.PHONY: all physics interval-verifier verify verify-all clean

all: physics interval-verifier

physics: native/libcq_physics.so

native/libcq_physics.so: native/cq_core.cpp native/frozen_base.cpp
	$(CXX) -O3 -std=c++17 -fPIC $(SHLIB_FLAGS) native/cq_core.cpp -o native/libcq_physics.so

interval-verifier: audit/iv_audit_v2

audit/iv_audit_v2: audit/iv_audit_v2.cpp
	$(CXX) -O2 -std=c++17 -frounding-math -fno-fast-math -ffp-contract=off -pthread audit/iv_audit_v2.cpp -o audit/iv_audit_v2

verify: physics
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B scripts/verify_results.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B scripts/verify_checkpoints.py --sample 30

verify-all: all
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B scripts/verify_results.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B scripts/verify_checkpoints.py --all
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -B audit/run_interval_audit.py

clean:
	rm -f native/libcq_physics.so audit/iv_audit_v2 audit/iv_audit_inputs.txt audit/iv_audit_out.csv
	find . -type d -name "__pycache__" -exec rm -rf {} +
