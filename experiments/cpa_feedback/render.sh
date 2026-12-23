#!/bin/bash
set -eu
python experiments/cpa_feedback/report_values.py
cd docs/mh_peira/conditional/feedback
tempdir="$(mktemp -d)"
for i in 1 2; do
 pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tempdir" review.tex >"$tempdir/console" || { tail -24 "$tempdir/console"; exit 1; }
done
grep -E 'Overfull|Output written' "$tempdir/console" || true
cp "$tempdir/review.pdf" review.pdf
