"""Turn synthetic page records into churro-3B training examples in its own HistoricalDocument XML.

The format probe (train/probe_churro_format.py, 2026-12-01, 5 pages) showed that base churro-3B,
given its native system prompt, emits:
  HistoricalDocument > Metadata (Language, WritingDirection, PhysicalDescription, Description, Script)
                     > Page > Header? / Body > Paragraph > Line, MarginalNote placement=...
So training targets use the same schema. Mapping (Shardul chose MarginalNote for gloss, 2026-12-01):
- running_head → Header/Heading type="running_title";
- page_number → Header/PageNumber;
- main (one region per column) → Body/Paragraph;
- gloss_left / gloss_right → Body/MarginalNote placement="left_margin" / "right_margin";
- note → Body/MarginalNote, placement on the side it sits.
Regions appear in the record's region_order, and lines in reading order.

Reads synth/out/<batch>/*.json (page records) and writes train/examples.jsonl as {id, image, target, kind,
source_pages}, the contract in docs/CONTRACTS.md section 3.

GOTCHA: Metadata holds only facts true of every synthetic page (Latin, Latin script, ltr). The
base model writes a free-text Description ("likely Livy's Ab Urbe Condita"), which is a guess.
Teaching a guessed description would train the model to invent, so it is never written.
"""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
NS = "http://example.com/historicaldocument"  # the namespace churro-3B itself emits
SYSTEM = "Transcribe the entirety of this historical document to XML format."


def page_to_xml(rec):
    """Render one page record as churro HistoricalDocument XML (string)."""
    W = rec["size"][0]
    lines_by_region = {}
    for l in sorted(rec["lines"], key=lambda l: l["reading_index"]):
        lines_by_region.setdefault(l["region"], []).append(l)
    header, body = [], []
    for rid in rec["region_order"]:
        reg = rec["regions"][rid]
        ls = lines_by_region.get(rid, [])
        if not ls:
            continue
        txt = [escape(l["text"]) for l in ls]
        role = reg["role"]
        if role == "running_head":
            header.append(f'      <Heading type="running_title">{" ".join(txt)}</Heading>')
        elif role == "page_number":
            header.append(f"      <PageNumber>{' '.join(txt)}</PageNumber>")
        elif role == "main":
            body.append("      <Paragraph>\n" + "\n".join(f"        <Line>{t}</Line>" for t in txt) + "\n      </Paragraph>")
        else:  # gloss or note: placed by which half of the leaf its box centre falls in
            cx = (reg["box"][0] + reg["box"][2]) / 2
            side = "left_margin" if cx < W / 2 else "right_margin"
            body.append(f'      <MarginalNote placement="{side}">\n' + "\n".join(f"        <Line>{t}</Line>" for t in txt)
                        + "\n      </MarginalNote>")
    out = [f'<HistoricalDocument xmlns="{NS}">',
           "  <Metadata>", "    <Language>Latin</Language>", "    <WritingDirection>ltr</WritingDirection>",
           "    <Script>Latin</Script>", "  </Metadata>", "  <Page>"]
    if header:
        out += ["    <Header>"] + [h.replace("      ", "      ", 1) for h in header] + ["    </Header>"]
    out += ["    <Body>"] + body + ["    </Body>", "  </Page>", "</HistoricalDocument>"]
    return "\n".join(out)


def main():
    """CLI: convert every page record in --pages DIR to examples appended to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="directory of page records (<name>.json + <name>.png)")
    ap.add_argument("--out", default="train/examples.jsonl")
    a = ap.parse_args()
    d = ROOT / a.pages
    rows = []
    for jf in sorted(d.glob("*.json")):
        if jf.name.endswith(".layout.json") or jf.name == "batch.json":
            continue
        rec = json.loads(jf.read_text())
        rows.append({"id": f"synth/{rec['page']}", "image": str((d / f"{rec['page']}.png").relative_to(ROOT)),
                     "system": SYSTEM, "target": page_to_xml(rec), "kind": "synthetic_page", "source_pages": [rec["page"]]})
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} examples -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
