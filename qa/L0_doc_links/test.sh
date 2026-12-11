#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source ../common/util.sh
create_logs_dir "L0_doc_links"

mkdir -p $LOGS_DIR/logs
LOG=$LOGS_DIR/logs/test.log
CONFIG="`pwd`/mkdocs.yml"
RET=0

exec mkdocs serve -f $CONFIG > $LOG &
PID=$!
sleep 20

# Stop mkdocs. A background job of a non-interactive shell starts with SIGINT
# ignored, so SIGINT (kill -2) never stops it; use SIGTERM and fall back to
# SIGKILL so this step can never hang.
kill -TERM $PID 2>/dev/null || true
for _ in $(seq 1 15); do
    kill -0 $PID 2>/dev/null || break
    sleep 1
done
if kill -0 $PID 2>/dev/null; then
    kill -KILL $PID 2>/dev/null || true
fi
# wait returns the killed job's status (143); it must not trip set -e.
wait $PID 2>/dev/null || true

if [[ ! -z `grep "invalid url" $LOG` ]]; then
    cat $LOG
    RET=1
fi


if [ $RET -eq 0 ]; then
    echo -e "\n***\n*** Test PASSED\n***"
else
    echo -e "\n***\n*** Test FAILED\n***"
fi
exit $RET
