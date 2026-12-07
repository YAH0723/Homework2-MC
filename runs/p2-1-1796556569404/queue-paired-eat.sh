set -u
run="$1"
d="runs/$run"
for job in bc-paired:570 teacher-eat:450; do
  while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do sleep 3; done
  stage="${job%:*}"
  cap="${job#*:}"
  date -Is
  bash "$d/run_real.sh" "$run" "$stage" "$cap"
  code=$?
  printf 'STAGE %s EXIT %s\n' "$stage" "$code"
done

