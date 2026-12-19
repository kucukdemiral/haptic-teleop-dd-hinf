#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/../media/diagrams"
mkdir -p "${OUT_DIR}"

for tex in dd_hinf_teleop_architecture fbsp_lft_ellipsoid surgical_palpation_mechanics; do
    echo "Compiling ${tex}.tex ..."
    (cd "${SCRIPT_DIR}" && pdflatex -interaction=nonstopmode -halt-on-error "${tex}.tex" >/dev/null)
    pdftoppm -png -r 260 -singlefile "${SCRIPT_DIR}/${tex}.pdf" "${OUT_DIR}/${tex}"
    rm -f "${SCRIPT_DIR}/${tex}.aux" "${SCRIPT_DIR}/${tex}.log" "${SCRIPT_DIR}/${tex}.pdf"
done
echo "All 3 TikZ diagrams compiled into ${OUT_DIR}"
