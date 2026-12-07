#!/bin/sh
# Prepared safety gate only: there is no validated campaign entry point yet.
printf '%s
' 'NO-GO: corrected multipass initialization/checkpoint/evaluation integration is not validated. No process launched.' >&2
exit 2
