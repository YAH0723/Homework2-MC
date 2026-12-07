set -u
run="$1"
d="runs/$run"
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do sleep 3; done
for job in tools-replay:230 bc-paired:570; do
  stage="${job%:*}"
  cap="${job#*:}"
  date -Is
  bash "$d/run_real.sh" "$run" "$stage" "$cap"
  code=$?
  printf 'STAGE %s EXIT %s\n' "$stage" "$code"
  if test "$code" -ne 0; then break; fi
done

