"""Export manuscript PDFs with final typography and estimator legends."""

import copy
import io
import math
from pathlib import Path
import re

import numpy as np
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, DecodedStreamObject, NameObject
import pypdfium2 as pdfium

AXIS_LABEL_PT = 14
LEGEND_PT = 11
LEGEND_LENGTH_FACTOR = 1.6
LEGEND_INSET_PT = 12
NUMBER = rb"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?"
HANDLE = re.compile(
    rb"(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+m\s+"
    rb"(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+l\s+"
    rb"(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+l\s+S"
)
MOVE = re.compile(NUMBER + rb"\s+" + NUMBER + rb"\s+m\b")
CELL = re.compile(
    rb"(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+" rb"(" + NUMBER + rb")\s+(" + NUMBER + rb")\s+re\s+W\s+n"
)

def compose(first, second):
    """Compose two PDF affine transformations."""
    a, b, c, d, e, f = first
    g, h, i, j, k, l = second
    return (a * g + c * h, b * g + d * h, a * i + c * j, b * i + d * j, a * k + c * l + e, b * k + d * l + f)

def graphics_tokens(data):
    """Locate graphics-state operators outside PDF strings and names."""
    spaces = b"\x00\t\n\x0c\r "
    delimiters = spaces + b"()<>[]{}/%"
    result = []
    index = 0
    while index < len(data):
        byte = data[index]
        if byte in spaces:
            index += 1
        elif byte == 37:
            while index < len(data) and data[index] not in b"\r\n":
                index += 1
        elif byte == 40:
            depth = 1
            index += 1
            while depth:
                byte = data[index]
                if byte == 92:
                    index += 2
                    continue
                depth += (byte == 40) - (byte == 41)
                index += 1
        elif byte == 47:
            index += 1
            while index < len(data) and data[index] not in delimiters:
                index += 1
        elif byte == 60 and data[index : index + 2] != b"<<":
            index = data.index(b">", index) + 1
        elif byte in b"<>[]{}":
            index += 1
        else:
            first = index
            while index < len(data) and data[index] not in delimiters:
                index += 1
            token = data[first:index]
            if token in (b"q", b"Q"):
                result.append((token, first, index))
    return result

def text_groups(page, reader, raw):
    """Identify the isolated text groups and their inherited transformations."""
    operations = ContentStream(page.get_contents(), reader).operations
    tokens = iter(graphics_tokens(raw))
    groups = {}
    stack = []
    matrix = (1, 0, 0, 1, 0, 0)
    text = None
    for index, (values, operator) in enumerate(operations):
        if operator == b"q":
            token, first, stop = next(tokens)
            groups[index] = {"matrix": matrix, "first": first, "insert": stop, "fonts": [], "effective": []}
            stack.append(index)
        elif operator == b"Q":
            token, _, stop = next(tokens)
            group = groups[stack.pop()]
            group["stop"] = stop
            matrix = group["matrix"]
        elif operator == b"cm":
            matrix = compose(matrix, tuple(float(v) for v in values))
        elif operator == b"BT":
            text = stack[-1]
        elif operator == b"ET":
            text = None
        elif operator == b"Tf":
            group = groups[text]
            size = float(values[1])
            group["fonts"].append(size)
            group["effective"].append(size * math.hypot(matrix[0], matrix[1]))
    for group in groups.values():
        if group["fonts"]:
            group["font"] = max(group["fonts"])
            group["size"] = max(group["effective"])
    return [g for g in groups.values() if g["fonts"]]

def isolated_page(page, group, raw):
    """Make an in-memory page containing one existing text group."""
    prefix = b"q\n" + (" ".join(f"{v:.12g}" for v in group["matrix"]) + " cm\n").encode()
    stream = DecodedStreamObject()
    stream.set_data(prefix + raw[group["first"] : group["stop"]] + b"\nQ\n")
    isolated = copy.copy(page)
    isolated[NameObject("/Contents")] = stream
    return isolated

def bounds(page):
    """Measure the exact embedded glyphs in their existing physical positions."""
    writer = PdfWriter()
    writer.add_page(page)
    buffer = io.BytesIO()
    writer.write(buffer)
    document = pdfium.PdfDocument(buffer.getvalue())
    rendered = document[0]
    boxes = [obj.get_bounds() for obj in rendered.get_objects()]
    boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    rendered.close()
    document.close()
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))

def transform(group, anchor, factor):
    "Scale text around the physical anchor."
    a, b, c, d, e, f = group["matrix"]
    det = a * d - b * c
    x = (d * (anchor[0] - e) - c * (anchor[1] - f)) / det
    y = (-b * (anchor[0] - e) + a * (anchor[1] - f)) / det
    values = (factor, 0, 0, factor, (1 - factor) * x, (1 - factor) * y)
    return ("\n" + " ".join(f"{v:.12g}" for v in values) + " cm\n").encode()

def write_content(reader, content):
    "Write the modified PDF page."
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    stream = DecodedStreamObject()
    stream.set_data(content)
    writer.pages[0][NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()

def normalize_fonts(pdf_data, filename):
    """Insert text transformations into the untouched source graphics stream."""
    reader = PdfReader(io.BytesIO(pdf_data))
    page = reader.pages[0]
    raw = page.get_contents().get_data()
    groups = text_groups(page, reader, raw)
    qt = "Qt" in reader.metadata.get("/Producer", "")
    selected = []
    if qt:
        cluster = []
        for group in groups + [None]:
            if (
                group is not None
                and group["font"] == 26
                and not math.isclose(group["size"], AXIS_LABEL_PT, abs_tol=1e-6)
            ):
                cluster.append(group)
            elif cluster:
                selected.append((cluster, AXIS_LABEL_PT, "label"))
                cluster = []
    else:
        for group in groups:
            if group["font"] not in (10, 13, 14):
                continue
            text = isolated_page(page, group, raw).extract_text().strip()
            if filename.endswith("lih_density.pdf") and text in ("Li", "H"):
                continue
            role = "legend" if group["font"] == 10 else "label"
            target = LEGEND_PT if role == "legend" else AXIS_LABEL_PT
            if not math.isclose(group["size"], target, abs_tol=1e-6):
                selected.append(([group], target, role))
    insertions = []
    for cluster, target, role in selected:
        boxes = [bounds(isolated_page(page, group, raw)) for group in cluster]
        boxes = [box for box in boxes if box is not None]
        if not boxes:
            continue
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        anchor = ((box[0] + box[2]) / 2 if role == "label" else box[0], (box[1] + box[3]) / 2)
        for group in cluster:
            factor = target / group["size"]
            insertions.append((group["insert"], transform(group, anchor, factor)))
    if not insertions:
        return pdf_data
    content = raw
    for position, addition in sorted(insertions, reverse=True):
        content = content[:position] + addition + content[position:]
    return write_content(reader, content)

def legend_bounds(page, reader, raw):
    """Measure the visible text and handle bounds in PDF coordinates."""
    temporary = copy.copy(page)
    stream = DecodedStreamObject()
    stream.set_data(raw)
    temporary[NameObject("/Contents")] = stream
    groups = text_groups(temporary, reader, raw)[-3:]
    boxes = [bounds(isolated_page(temporary, group, raw)) for group in groups]
    handles = [
        match
        for match in HANDLE.finditer(raw)
        if np.allclose(list(map(float, match.groups()))[1::2], float(match.group(2)))
    ][-3:]
    coords = [list(map(float, match.groups())) for match in handles]
    return (
        (
            min(min(box[0] for box in boxes), min(row[0] for row in coords) - 1),
            min(min(box[1] for box in boxes), min(row[1] for row in coords) - 4),
            max(max(box[2] for box in boxes), max(row[4] for row in coords) + 1),
            max(max(box[3] for box in boxes), max(row[1] for row in coords) + 4),
        ),
        groups,
        handles,
    )

def extend_legend(pdf_data):
    "Adjust the legend handles, markers and text positions."
    reader = PdfReader(io.BytesIO(pdf_data))
    page = reader.pages[0]
    raw = page.get_contents().get_data()
    matches = []
    for match in HANDLE.finditer(raw):
        values = list(map(float, match.groups()))
        if values[0] < values[2] < values[4] and np.allclose(values[1::2], values[1]):
            matches.append(match)
    handles = matches[-3:]
    geometry = [list(map(float, match.groups())) for match in handles]
    lengths = [row[4] - row[0] for row in geometry]
    extra = (LEGEND_LENGTH_FACTOR - 1) * lengths[0]
    right_anchored = geometry[0][0] > float(page.mediabox.width) / 2
    start_shift = -extra if right_anchored else 0
    text_shift = 0 if right_anchored else extra
    marker_shift = start_shift + extra / 2
    groups = [group for group in text_groups(page, reader, raw) if group["first"] > handles[0].start()]
    edits = []
    for index, (match, coords, group) in enumerate(zip(handles, geometry, groups)):
        x0, y, xm, _, x1, _ = coords
        updated = f"{x0 + start_shift:.9f} {y:.9f} m\n{xm + marker_shift:.9f} {y:.9f} l\n{x1 + text_shift:.9f} {y:.9f} l\n\nS".encode()
        edits.append((match.start(), match.end(), updated))
        if index < 2:
            marker = raw[match.end() : group["first"]]
            move = MOVE.search(marker)
            fills = list(re.finditer(rb"\bB\b", marker))
            first = match.end() + move.start()
            stop = match.end() + fills[0].end()
            shifted = f"q\n1 0 0 1 {marker_shift:.9f} 0 cm\n".encode() + raw[first:stop] + b"\nQ"
            edits.append((first, stop, shifted))
        if text_shift:
            edits.append((group["insert"], group["insert"], f"\n1 0 0 1 {text_shift:.9f} 0 cm\n".encode()))
    content = raw
    for first, stop, replacement in sorted(edits, reverse=True):
        content = content[:first] + replacement + content[stop:]
    expanded_bounds, updated_groups, updated_handles = legend_bounds(page, reader, content)
    cells = [list(map(float, match.groups())) for match in CELL.finditer(raw)]
    cells = [cell for cell in cells if cell[2] > 100 and cell[3] > 100]
    axes_left, axes_bottom, _, _ = cells[0]
    dx = axes_left + LEGEND_INSET_PT - expanded_bounds[0]
    dy = axes_bottom + LEGEND_INSET_PT - expanded_bounds[1]
    first = updated_handles[0].start()
    stop = updated_groups[-1]["stop"]
    addition = f"q\n1 0 0 1 {dx:.9f} {dy:.9f} cm\n".encode()
    translated = content[:first] + addition + content[first:stop] + b"\nQ\n" + content[stop:]
    content = translated
    return write_content(reader, content)

def export_pdf(figure, destination, **kwargs):
    """Render and finalize one PDF in memory, then write the final file."""
    destination = Path(destination)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf", **kwargs)
    pdf_data = normalize_fonts(buffer.getvalue(), destination.name)
    if destination.name.startswith("estimator"):
        pdf_data = extend_legend(pdf_data)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(pdf_data)
