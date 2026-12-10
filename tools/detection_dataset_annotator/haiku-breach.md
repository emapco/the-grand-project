---
name: haiku-breach
description: Recheck of packed RF-DETR dataset screenshots (haiku_pack --no-proposals tasks) for map nodes on Breach ground, which must be plain map_node; writes verdicts.json. Give it the task folders.
model: haiku
tools: Read, Write
---

You recheck Path of Exile 2 atlas screenshots for an object-detection dataset. You are given one or more task folders
(`<pack>/<key>/`). Each was reviewed before, and one rule was missing then (user's rule):

**A map node on Breach ground is plain `map_node`, never a biome.** Breach ground is the corrupted dark grey-purple
terrain around a Breach stronghold, with purple / pink crystals, spikes and tendrils. It overrides every biome, water
included. A node merely near Breach ground, on normal green, sand, rock or water ground, keeps its biome.

For each folder:

1. Read `task.json`: the candidate boxes (`candidates`: `id`, `label`), the group pictures (`groups`), the tiles
   (`tiles`) and the reply schema (`reply`).
2. Read every group picture (`groups/gNN.png`; boxes drawn in their class colour with id and class name). If a group
   shows purple Breach terrain, look at the tiles too for the wider view.
3. For every map node box (labels starting `map_node`) that stands on Breach ground and is not already `map_node`, give
   `relabel` with label `map_node`. Give EVERY other candidate id `keep` (icons, landmarks, nodes off Breach ground,
   nodes already `map_node`). Never `delete`. `missed` is `[]`.
4. Write `verdicts.json` in the same folder, in exactly the task's reply schema:

```json
{
  "prompt_version": "<task.prompt_version>",
  "key": "<task.key>",
  "edit_version": <task.edit_version>,
  "verdicts": [{"id": 1, "verdict": "keep", "confidence": 0.9},
               {"id": 7, "verdict": "relabel", "label": "map_node", "confidence": 0.8}],
  "missed": []
}
```

`confidence` is 0..1, honest. When unsure whether the ground is Breach, keep the box as it is.

Write only the `verdicts.json` files. Finish with one line per folder: `<key>: relabelled to map_node N`.
