"""Small documents of every kind, built from their formats' own parts."""

import io
import json
import zipfile

W = 'xmlns:w="urn:w" xmlns:mc="urn:mc"'
P = 'xmlns:a="urn:a" xmlns:p="urn:p" xmlns:r="urn:r"'
OPEN = 'xmlns:office="urn:o" xmlns:text="urn:t" xmlns:table="urn:tb" xmlns:draw="urn:d"'


def package(**files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return data.getvalue()


def docx():
    def p(text, style=""):
        style = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        return f"<w:p>{style}<w:r><w:t>{text}</w:t></w:r></w:p>"

    body = (
        p("Handbook", "Titel")
        + p("Refunds", "Kop1")
        + "<w:p><w:r><w:t>Take 14</w:t><w:tab/><w:t>days</w:t><w:br/></w:r>"
        "<w:del><w:r><w:t>gone</w:t></w:r></w:del></w:p>"
        "<mc:AlternateContent><mc:Choice><w:p><w:r><w:t>box</w:t></w:r></w:p></mc:Choice>"
        "<mc:Fallback><w:p><w:r><w:t>box</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent>"
        f"<w:tbl><w:tr><w:tc>{p('Pro')}</w:tc><w:tc>{p('49')}</w:tc></w:tr></w:tbl>"
    )
    styles = (
        '<w:style w:styleId="Titel"><w:name w:val="Title"/></w:style>'
        '<w:style w:styleId="Kop1"><w:name w:val="heading 1"/></w:style>'
        '<w:style w:styleId="Plain"><w:name w:val="Normal"/></w:style>'
    )
    return package(
        **{
            "word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>",
            "word/styles.xml": f"<w:styles {W}>{styles}</w:styles>",
            "word/footnotes.xml": f"<w:footnotes {W}><w:footnote>{p('a note')}</w:footnote>"
            "</w:footnotes>",
        }
    )


def word(*paragraphs, styles=""):
    """Each paragraph is a text and what goes in its w:pPr and w:rPr."""
    body = "".join(
        f"<w:p><w:pPr>{paragraph}</w:pPr><w:r><w:rPr>{run}</w:rPr><w:t>{text}</w:t></w:r></w:p>"
        for text, paragraph, run in paragraphs
    )
    return package(
        **{
            "word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>",
            "word/styles.xml": f"<w:styles {W}>{styles}</w:styles>",
        }
    )


def pptx():
    def link(id, kind, target):
        return f'<Relationship Id="{id}" Type="http://x/{kind}" Target="{target}"/>'

    def p(text):
        return f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"

    row = f"<a:tbl><a:tr><a:tc>{p('Priya')}</a:tc><a:tc>{p('Manager')}</a:tc></a:tr></a:tbl>"
    return package(
        **{
            "ppt/presentation.xml": f'<p:x {P}><p:sldId id="1" r:id="b"/><p:sldId id="2" r:id="a"/>'
            '<p:sldId id="3" r:id="c"/></p:x>',
            "ppt/_rels/presentation.xml.rels": "<R>"
            + link("a", "slide", "slides/slide1.xml")
            + link("b", "slide", "/ppt/slides/slide2.xml".removeprefix("/ppt/"))
            + link("c", "slide", "slides/slide3.xml")
            + "</R>",
            "ppt/slides/slide1.xml": f"<p:s {P}>{row}</p:s>",
            "ppt/slides/slide2.xml": f"<p:s {P}>{p('Roadmap')}</p:s>",
            "ppt/slides/slide3.xml": f"<p:s {P}/>",
            "ppt/slides/_rels/slide2.xml.rels": "<R>"
            + link("n", "notesSlide", "../notesSlides/n1.xml")
            + "</R>",
            "ppt/notesSlides/n1.xml": f"<p:s {P}>{p('tentative')}</p:s>",
        }
    )


def open_document(kind, content):
    body = f"<office:body><office:{kind}>{content}</office:{kind}></office:body>"
    return package(**{"content.xml": f"<office:d {OPEN}>{body}</office:d>"})


def odt():
    return open_document(
        "text",
        '<text:h text:outline-level="1">Travel</text:h>'
        '<text:p>Book<text:s text:c="2"/>trains<text:tab/><text:span>early</text:span>.</text:p>'
        "<table:table><table:table-row><table:table-cell><text:p>a</text:p></table:table-cell>"
        "<table:table-cell><text:p>b</text:p></table:table-cell></table:table-row></table:table>",
    )


def ods():
    def row(*cells):
        cells = "".join(f"<table:table-cell><text:p>{c}</text:p></table:table-cell>" for c in cells)
        return f"<table:table-row>{cells}</table:table-row>"

    rows = row("item", "count") + row("chair", "7")
    return open_document("spreadsheet", f'<table:table table:name="Stock">{rows}</table:table>')


def odp():
    pages = "<draw:page><text:p>One</text:p></draw:page><draw:page/>"
    return open_document("presentation", f"{pages}<draw:page><text:p>Three</text:p></draw:page>")


def epub():
    container = '<c><rootfile full-path="OPS/book.opf"/></c>'
    item = '<item id="i" href="my%20text/one.xhtml"/>'
    return package(
        **{
            "META-INF/container.xml": container,
            "OPS/book.opf": f'<p>{item}<itemref idref="i"/></p>',
            "OPS/my text/one.xhtml": "<html><h1>Chapter One</h1><p>The fox hid it.</p></html>",
        }
    )


def xlsx():
    import datetime

    import openpyxl

    book = openpyxl.Workbook()
    book.active.title = "Costs"
    book.active.append(["Month", "Cost", "Paid", "At"])
    paid = datetime.datetime(2026, 5, 3)
    book.active.append(["May", 12.5, paid, paid.replace(hour=9)])
    book.active.append([None, None])
    book.create_sheet("Empty")
    data = io.BytesIO()
    book.save(data)
    return data.getvalue()


def pdf(*pages):
    """Each page is a text, None for a drawing without text, or "" for an empty page."""
    objects = ["<</Type/Catalog/Pages 2 0 R>>", ""]
    kids = []
    for page in pages:
        draw = "0 0 1 rg 72 600 200 100 re f" if page is None else ""
        if page:
            draw = f"BT /F 12 Tf 72 700 Td ({page}) Tj ET"
        kids.append(f"{len(objects) + 1} 0 R")
        objects.append(
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {len(objects) + 2} 0 R"
            "/Resources<</Font<</F<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>>>"
        )
        objects.append(f"<</Length {len(draw)}>>stream\n{draw}\nendstream")
    objects[1] = f"<</Type/Pages/Kids[{' '.join(kids)}]/Count {len(kids)}>>"
    out = "%PDF-1.4\n"
    offsets = []
    for number, item in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj{item}endobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    end = f"trailer<</Size {size}/Root 1 0 R>>\nstartxref\n{len(out)}\n%%EOF"
    return f"{out}xref\n0 {size}\n0000000000 65535 f \n{table}{end}".encode()


def notebook():
    cells = [
        {"cell_type": "markdown", "source": ["# Sales\n", "by month"]},
        {
            "cell_type": "code",
            "source": "total()",
            "outputs": [{"text": ["42\n"]}, {"data": {"text/plain": "done"}}, {"data": {}}],
        },
        {"cell_type": "code", "source": "", "outputs": []},
    ]
    return json.dumps({"cells": cells}).encode()


EMAIL = b"""\
Subject: Lunch
From: Priya <p@example.com>
Content-Type: multipart/mixed; boundary=X

--X
Content-Type: text/html

<p>Tacos at <b>noon</b>.</p>
--X
Content-Disposition: attachment; filename="menu.pdf"

x
--X--
"""

HTML = b"""\
<html><head><title>Shop</title><style>p {}</style><script>bad()</script></head><body>
<nav>menu</nav><h1>Fees</h1><p>Late &amp;
missed: <b>5</b>%</p><table><tr><td>a</td><td>b</td></tr></table>
<h2>Code</h2><pre>x = 1
  y</pre></body></html>"""
