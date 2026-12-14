set -eu
d=runs/day-refine-01
python -m scripts.export_route3 "$d/run" --out "$d/compact" --compact-waits > "$d/export.log" 2>&1
python -m scripts.check_route3 "$d/compact" "$d/run/paired" > "$d/paired.log" 2>&1
python "$d/analyse.py" > "$d/result.log" 2>&1
python "$d/quality_view.py" > "$d/viewer.log" 2>&1
cat "$d/paired.log" "$d/result.log" "$d/viewer.log"
