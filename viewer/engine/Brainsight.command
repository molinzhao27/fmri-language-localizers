#!/bin/zsh
# Double-click from Finder on the analysis Mac. No navigator or network connection.
set -euo pipefail
cd "${0:A:h}/.."
# Use the local viewer venv, falling back to the legacy workspace venv.
python_path=""
for candidate in .venv/bin/python ../work/brainsight/venv/bin/python; do
    if [[ -x "$candidate" ]]; then
        python_path="$candidate"
        break
    fi
done
if [[ -z "$python_path" ]]; then
    print 'Set up the local environment first (run scripts/setup_venv.sh or see docs/brainsight.md).'
    exit 1
fi
if [[ $# -eq 0 ]]; then
    print 'Available full-head anatomy files'
    find "${BRAINSIGHT_DERIVATIVES:-../derivatives}/fmriprep" -name '*_desc-preproc_T1w.nii.gz' ! -name '*_space-*' -print 2>/dev/null || true
    if ! IFS= read -r "subject?Participant (for example SUB01): " || [[ -z "$subject" ]]; then
        print -u2 'No participant specified.'
        exit 1
    fi
    set -- "$subject"
fi
exec "$python_path" -B engine/brainsight_plan.py "$@"
