.PHONY: test lint bench profile capacity
test:
	python -m pytest -q
lint:
	python -m ruff check .
capacity:
	python -m benchmarks.bench_kv_cache --capacity-only
bench:
	python -m benchmarks.bench_attention
	python -m benchmarks.bench_rmsnorm
	python -m benchmarks.bench_kv_cache
	python -m benchmarks.plot_results
profile:
	python -m benchmarks.profile_attention
