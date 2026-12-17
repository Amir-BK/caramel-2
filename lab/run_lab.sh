set -e
cd /d/AstronomyDomine/tts_eval/caramel-2
../.venv/Scripts/python.exe tools/voxcpm_ref.py design-many ${CHARS:-lab/characters.json} lab/takes 6 20 2>&1 | grep -E "take|Error" || true
.venv/Scripts/python.exe tools/lab_score.py pick ${CHARS:-lab/characters.json} lab/takes lab/picks.json 2>&1 | grep -E "PICK|Error"
.venv/Scripts/python.exe -c "
import json
p=json.load(open('lab/picks.json'))
open('lab/encode.txt','w').write('\n'.join(f\"{v['best']}\tlab/{k}.npy\" for k,v in p.items()))"
../.venv/Scripts/python.exe tools/voxcpm_ref.py encode-many lab/encode.txt 2>&1 | grep -E "encoded|Error"
for n in $(.venv/Scripts/python.exe -c "import json;print(' '.join(c['name'] for c in json.load(open('${CHARS:-lab/characters.json}'))))"); do
  .venv/Scripts/python.exe tools/make_voice.py lab/$n.npy $n 2>&1 | tail -1
done
echo LAB_DONE
