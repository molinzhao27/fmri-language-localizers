#!/bin/zsh
# Double-click from Finder on the analysis Mac. No navigator or network connection.
set -eu
cd "${0:A:h}/.."
python_path=work/brainsight/venv/bin/python
if [[ ! -x "$python_path" ]]; then
    print 'Set up the local environment first as described in docs/brainsight.md.'
    exit 1
fi
if [[ $# -eq 0 ]]; then
    print 'Available full-head anatomy files'
    find derivatives/fmriprep -name '*_desc-preproc_T1w.nii.gz' ! -name '*_space-*' -print
    read "subject?Participant (for example NNC005): "
    set -- "$subject"
fi
exec "$python_path" code/brainsight_plan.py "$@"
