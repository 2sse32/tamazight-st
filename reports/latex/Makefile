RESULTS ?= ../../results

.PHONY: all results pdf clean

all: results pdf

results:
	python3 scripts/export_results.py --results $(RESULTS) --out generated

pdf:
	xelatex -interaction=nonstopmode main.tex
	bibtex main
	xelatex -interaction=nonstopmode main.tex
	xelatex -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.log *.toc *.lof *.lot *.out *.bbl *.blg chapitres/*.aux frontmatter/*.aux annexes/*.aux
