"""Re-evaluate standard memory on recorded states. Preserve original raw files."""
import json
from pathlib import Path
from mc_rl.features import EpisodeMemory, vectorize
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.tasks import TASK_INDEX

run=Path(__file__).parent/'run'
rows=[json.loads(line) for line in next(run.glob('000*/trace.jsonl')).read_text().splitlines()
      if line.endswith('}')]
mem=EpisodeMemory()
mem.observe(rows[0]['before'])
old_false, changed_labels = [], []
for row in rows:
    before, after, action = row['before'], row['after'], row['executed']
    if bool(before['table_near']) != mem.table_near(before):
        new_state = dict(before,table_near=float(mem.table_near(before)),
                         table_offset=mem.table_offset(before))
        old_false.append(row['row'])
        if not action_mask(new_state)[MACRO_INDEX[action]]:
            changed_labels.append(row['row'])
        a=vectorize(before,TASK_INDEX['survive_day'])
        b=vectorize(new_state,TASK_INDEX['survive_day'])
        assert (a != b).sum()==1
    if action == 'place_table' and after['crafting_table'] < before['crafting_table']:
        mem.place_table(before)
    mem.observe(after, previous=before, macro=action)
    if after['crafting_table'] > before['crafting_table'] and action != 'craft_table':
        print('Pickup',row['row'],'old proximity',after['table_near'],'corrected',mem.table_near(after))
        assert not mem.table_near(after)
print('Through',len(rows),'actions. Rows with modified proximity:',old_false)
print('Observed labels made illegal by the correction:',changed_labels)
assert not changed_labels
