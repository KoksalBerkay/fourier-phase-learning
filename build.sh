#!/bin/sh
set -eu
cd "$(dirname "$0")/paper"
export SOURCE_DATE_EPOCH=1798416000 FORCE_SOURCE_DATE=1
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
for pass in 1 2 3; do
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
done
if grep -E 'Warning|Overfull|Underfull|^!' main.log main.blg; then
    exit 1
fi
