"""Everything specific to the BGL log format (SRS 2.1 rule 10). Other datasets plug in their own adapter."""
from __future__ import annotations

import polars as pl

# Appendix A: ten space-separated fields, the tenth is free text. No lookarounds, so Polars (Rust regex) can run it.
PAT = (r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\S+) (?P<node>\S+) (?P<ts>\S+) "
       r"(?P<node2>\S+) (?P<type>\S+) (?P<component>\S+) (?P<level>\S+) ?(?P<content>.*)$")

# Fallback for lines whose location is "-" and whose duplicate-location field is missing or holds a message fragment
# (316 lines in the real file, e.g. "- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL Kill job ...").
# It anchors on the type token (RAS or NULL) instead of counting fields.
PAT_ALT = (r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\S+) (?P<node>-) (?P<ts>\S+) (?:(?P<node2>.*?) )?"
           r"(?P<type>RAS|NULL) (?P<component>\S+) (?P<level>\S+) ?(?P<content>.*)$")
FIELDS = ["label", "epoch", "date", "node", "ts", "node2", "type", "component", "level", "content"]

DROP = ["date", "node2", "ts"]             # redundant with epoch / node


def parse_expr(raw: pl.Expr) -> list[pl.Expr]:
    """Primary regex, with the fallback applied only to rows whose location field is '-'."""
    p, a = raw.str.extract_groups(PAT), raw.str.extract_groups(PAT_ALT)
    use_alt = (p.struct.field("node") == "-") & a.struct.field("label").is_not_null()
    return [pl.when(use_alt).then(a.struct.field(f)).otherwise(p.struct.field(f)).alias(f) for f in FIELDS]


def location_columns(node: pl.Expr) -> list[pl.Expr]:
    """Split a BGL location such as R02-M1-N0-C:J12-U11 into rack, midplane and node card. NULL becomes UNKNOWN."""
    node = pl.when(node == "-").then(pl.lit("UNKNOWN")).otherwise(node)
    return [
        node.str.extract(r"^(R\d+)").fill_null("UNKNOWN").alias("rack"),
        node.str.extract(r"^(R\d+-M\d)").fill_null("UNKNOWN").alias("midplane"),
        node.str.extract(r"^(R\d+-M\d-[NLS][0-9A-F]+)").fill_null("UNKNOWN").alias("nodecard"),
    ]


def is_alert(label: pl.Expr) -> pl.Expr:
    return label != "-"
