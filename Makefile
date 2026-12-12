.PHONY: check demo bench boundary
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl

demo:
	python3 -m arl.cli

bench:
	python3 -m benchmarks.run

boundary:
	python3 -m benchmarks.boundary
