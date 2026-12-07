import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from head import HEAD
from body1 import TOP
from blocks import B
from body4 import FOOT

D = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("POSTER_OUT", os.path.join(D, "..", "out"))
os.makedirs(OUT, exist_ok=True)
f = float(sys.argv[1]) if len(sys.argv) > 1 else 0.72
cuts = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [5, 10]

ACTS = ["The round, and the assumption inside it",
        "One operator, and the two channels it separates",
        "The evidence, and what to change"]

# renumber the story sections sequentially, in document order
import itertools
_n = itertools.count(1)
BB = []
for k, html in B:
    html = re.sub(r'<h2><i>\d+</i>', lambda m: '<h2><i>%d</i>' % next(_n), html, count=1)
    BB.append((k, html))
B = BB

groups = [B[:cuts[0]], B[cuts[0]:cuts[1]], B[cuts[1]:]]
cols = []
for i, g in enumerate(groups):
    cols.append('<div class="col"><div class="act"><b>Act %d</b>%s</div>\n' % (i+1, ACTS[i])
                + "\n".join(h for _, h in g) + "\n</div>")

doc = (HEAD + TOP + '<main>\n' + "\n".join(cols) + '\n</main>\n'
       + FOOT + '\n</div></div></div>\n</body></html>\n')
assert "—" not in doc and "&mdash;" not in doc, "em dash present"
open(os.path.join(OUT, "poster9_a0.html"), "w").write(doc)

PW, PH = 594, 841
h = doc
style = h[h.index("<style>"):h.index("</style>")]
scaled = re.sub(r'(?<![\w.])(\d+(?:\.\d+)?)mm', lambda m: f"{float(m.group(1))*f:.4g}mm", style)
scaled = scaled.replace(f"{841*f:.4g}mm", "841mm").replace(f"{1189*f:.4g}mm", "1189mm")
h = h.replace(style, scaled)
h = h.replace("--pw:841mm; --ph:1189mm; --s:1;", f"--pw:{PW}mm; --ph:{PH}mm; --s:1;")
h = h.replace("@page{size:var(--pw) var(--ph);margin:0}", f"@page{{size:{PW}mm {PH}mm;margin:0}}")
h = re.sub(r'\.sheet\{width:841mm;height:1189mm;', f'.sheet{{width:{PW}mm;height:{PH}mm;', h)
h = re.sub(r'\.frame\{width:calc\(841mm \* var\(--s\)\);height:calc\(1189mm \* var\(--s\)\);',
           f'.frame{{width:calc({PW}mm * var(--s));height:calc({PH}mm * var(--s));', h)

# inline style="" attributes carry mm too; scale them the same way
def _scale_attr(m):
    return 'style="' + re.sub(r'(?<![\w.])(\d+(?:\.\d+)?)mm',
                              lambda k: f"{float(k.group(1))*f:.4g}mm", m.group(1)) + '"'
head_end = h.index("</style>")
h = h[:head_end] + re.sub(r'style="([^"]*mm[^"]*)"', _scale_attr, h[head_end:])
open(os.path.join(OUT, "poster9_a1.html"), "w").write(h)
print(f"f={f} cuts={cuts}  body {6.2*f:.2f}mm = {6.2*f*2.8346:.1f}pt")
print("  ".join("|".join(k for k,_ in g) for g in groups))
