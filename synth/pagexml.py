"""Export a synth/page.py page record as PAGE XML (2019-07-15), the layout format Andrew's tools use.

PAGE is the standard interchange format for document layout (Transkribus, eScriptorium, Kraken),
and ancient-text-ocr pins this schema (schema/pinned/pagecontent_2019-07-15.xsd). Each region
becomes a TextRegion with a PAGE type:
- main → paragraph;
- gloss → other, custom structure gloss;
- note → marginalia;
- running_head → header;
- page_number → page-number.
Each line becomes a TextLine with box Coords, a Baseline and its exact label in TextEquiv. The
region reading order is an OrderedGroup, and note→line anchors are Relations of type "link".
Called by page.save_page() for every page written.

GOTCHA: line and region shapes are axis-aligned boxes from the placed ink, not tight polygons. That
is exact for where we put the ink, but looser than a hand-drawn polygon. A tool expecting tight
polygons will see some paper inside each box.
"""

from datetime import datetime, timezone
from xml.sax.saxutils import escape, quoteattr

NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
TYPES = {"main": ("paragraph", None), "gloss": ("other", "structure {type:gloss;}"),
         "note": ("marginalia", None), "running_head": ("header", None), "page_number": ("page-number", None)}


def _pts(b):
    """Box [x0, y0, x1, y1] → PAGE points string, clockwise from top-left."""
    x0, y0, x1, y1 = b
    return f"{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"


def to_page_xml(rec, image_filename):
    """Return the PAGE XML document (str) for one page record."""
    W, H = rec["size"]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    out = [f'<?xml version="1.0" encoding="UTF-8"?>',
           f'<PcGts xmlns="{NS}">',
           f'  <Metadata><Creator>CHURRO-Synthesis synth/page.py</Creator><Created>{ts}</Created>'
           f'<LastChange>{ts}</LastChange></Metadata>',
           f'  <Page imageFilename={quoteattr(image_filename)} imageWidth="{W}" imageHeight="{H}">']
    order = rec.get("region_order") or list(rec["regions"])
    out.append('    <ReadingOrder><OrderedGroup id="ro_main">')
    for i, rid in enumerate(order):
        out.append(f'      <RegionRefIndexed index="{i}" regionRef="r_{rid}"/>')
    out.append('    </OrderedGroup></ReadingOrder>')
    by_line = {l["reading_index"]: l for l in rec["lines"]}
    if rec.get("links"):
        out.append('    <Relations>')
        for k, lk in enumerate(rec["links"]):
            tgt = by_line[lk["to_reading_index"]]
            out.append(f'      <Relation id="rel_{k}" type="link" custom={quoteattr("note_to_line {target_line:l_" + str(tgt["reading_index"]) + ";}")}>'
                       f'<SourceRegionRef regionRef="r_{lk["from"]}"/><TargetRegionRef regionRef="r_{tgt["region"]}"/></Relation>')
        out.append('    </Relations>')
    for rid in order:
        reg = rec["regions"][rid]
        t, custom = TYPES.get(reg["role"], ("other", None))
        cattr = f' custom={quoteattr(custom)}' if custom else ""
        out.append(f'    <TextRegion id="r_{rid}" type="{t}"{cattr}>')
        out.append(f'      <Coords points="{_pts(reg["box"])}"/>')
        lines = sorted((l for l in rec["lines"] if l["region"] == rid), key=lambda l: l["reading_index"])
        for l in lines:
            x0, y0, x1, y1 = l["box"]
            by = int(round(l["baseline_y"]))
            out.append(f'      <TextLine id="l_{l["reading_index"]}" custom={quoteattr("source {id:" + l["line_id"].replace(";", "_") + ";}")}>')
            out.append(f'        <Coords points="{_pts(l["box"])}"/>')
            out.append(f'        <Baseline points="{x0},{by} {x1},{by}"/>')
            out.append(f'        <TextEquiv><Unicode>{escape(l["text"])}</Unicode></TextEquiv>')
            out.append('      </TextLine>')
        text = "\n".join(l["text"] for l in lines)
        out.append(f'      <TextEquiv><Unicode>{escape(text)}</Unicode></TextEquiv>')
        out.append('    </TextRegion>')
    out += ['  </Page>', '</PcGts>', '']
    return "\n".join(out)
