#!/usr/bin/env bash
# Compila main.tex con TeX Live en Docker (imagen: texlive/texlive:latest-medium + tlmgr install ieeetran). En Overleaf no hace falta.
cd "$(dirname "$0")" && docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/w" -w /w paper-ieee latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > compilar.log 2>&1
rc=$?; grep -E '^!|undefined|Overfull.*[0-9]{2,}\.[0-9]+pt|Output written' main.log | sort -u | head -20; exit $rc
