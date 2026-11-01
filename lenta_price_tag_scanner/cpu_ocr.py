"""CPU text extraction and conservative local catalogue lookup."""

import csv
import re
import sqlite3
from urllib.parse import parse_qsl, urlparse

from .constants import PRICE_LAYOUT_DEFAULTS

FIELDS = (
    "filename product_name price_default price_card price_discount barcode discount_amount "
    "id_sku print_datetime code additional_info color special_symbols frame_timestamp "
    "x_min y_min x_max y_max qr_code_barcode price1_qr price2_qr price3_qr price4_qr "
    "wholesale_level_1_count wholesale_level_1_price wholesale_level_2_count "
    "wholesale_level_2_price action_price_qr action_code_qr"
).split()
QR_KEYS = {
    "barcode": "qr_code_barcode",
    "b": "qr_code_barcode",
    "price1": "price1_qr",
    "p1": "price1_qr",
    "price2": "price2_qr",
    "p2": "price2_qr",
    "price3": "price3_qr",
    "p3": "price3_qr",
    "price4": "price4_qr",
    "p4": "price4_qr",
    "wholesaleLevel1Count": "wholesale_level_1_count",
    "wL1C": "wholesale_level_1_count",
    "wholesaleLevel1Price": "wholesale_level_1_price",
    "wL1P": "wholesale_level_1_price",
    "wholesaleLevel2Count": "wholesale_level_2_count",
    "wL2C": "wholesale_level_2_count",
    "wholesaleLevel2Price": "wholesale_level_2_price",
    "wL2P": "wholesale_level_2_price",
    "actionPrice": "action_price_qr",
    "aP": "action_price_qr",
    "actionCode": "action_code_qr",
    "aC": "action_code_qr",
}


def valid_gtin(value):
    if not value.isdigit() or len(value) not in (8, 12, 13, 14):
        return False
    total = sum(
        int(digit) * (3 if index % 2 == 0 else 1)
        for index, digit in enumerate(reversed(value[:-1]))
    )
    return (10 - total % 10) % 10 == int(value[-1])


def qr_fields(payload):
    try:
        decoded = json.loads(payload)
    except (ValueError, TypeError):
        decoded = dict(parse_qsl(urlparse(payload).query or payload, keep_blank_values=True))
    if not isinstance(decoded, dict):
        return {}
    return {
        QR_KEYS[key]: str(value)
        for key, value in decoded.items()
        if key in QR_KEYS and value is not None and not isinstance(value, (dict, list))
    }


def catalogue(csv_path, db_path, encoding):
    """Build once, retain ambiguous codes, reject stale or partial indexes."""
    signature = checksum(csv_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (hash TEXT)")
    previous = connection.execute("SELECT hash FROM metadata").fetchone()
    if previous:
        if previous[0] != signature:
            connection.close()
            raise ValueError("Catalogue changed; choose a new catalogue_db path")
        return connection
    with connection:
        connection.execute("DROP TABLE IF EXISTS products")
        connection.execute("DROP TABLE IF EXISTS names")
        connection.execute("CREATE TABLE products (fullname TEXT, code TEXT)")
        connection.execute("CREATE VIRTUAL TABLE names USING fts5(fullname, code UNINDEXED)")
        with csv_path.open(encoding=encoding, newline="") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            if reader.fieldnames != ["fullname", "code"]:
                raise ValueError(f"Unexpected catalogue columns: {reader.fieldnames}")
            batch = []
            for row in reader:
                batch.append((row["fullname"].strip(), row["code"].strip()))
                if len(batch) == 5000:
                    connection.executemany("INSERT INTO products VALUES (?,?)", batch)
                    connection.executemany("INSERT INTO names VALUES (?,?)", batch)
                    batch.clear()
            connection.executemany("INSERT INTO products VALUES (?,?)", batch)
            connection.executemany("INSERT INTO names VALUES (?,?)", batch)
        connection.execute("CREATE INDEX by_code ON products(code)")
        connection.execute("INSERT INTO metadata VALUES (?)", (signature,))
    return connection


def match_catalog(connection, codes, name, top_k):
    matches = set()
    for code in codes:
        matches.update(
            connection.execute(
                "SELECT DISTINCT fullname, code FROM products WHERE code=?", (code,)
            ).fetchall()
        )
    if len(matches) == 1:
        fullname, code = next(iter(matches))
        return dict(fullname=fullname, code=code), []
    tokens = [token for token in re.findall(r"[^\W_]+", name.lower()) if len(token) >= 3][:8]
    if not tokens:
        return None, []
    query = " OR ".join('"' + token + '"' for token in tokens)
    candidates = connection.execute(
        "SELECT fullname, code, min(rank) AS rank FROM names WHERE names MATCH ? GROUP BY fullname, code ORDER BY rank LIMIT ?",
        (query, top_k),
    ).fetchall()
    return None, [
        dict(fullname=fullname, code=code, rank=rank) for fullname, code, rank in candidates
    ]


def parse_text(lines, height, name_fraction, confidence):
    usable = [(bbox, text, score) for bbox, text, score in lines if score >= confidence]
    text = " ".join(item[1] for item in usable)
    names = [
        item[1]
        for item in sorted(usable, key=lambda item: min(point[1] for point in item[0]))
        if min(point[1] for point in item[0]) < height * name_fraction
        and len(re.findall("[a-zA-Zа-яА-ЯёЁ]", item[1])) >= 3
    ]
    fields = {"product_name": " ".join(names)}
    discounts = re.findall(r"-?\s*\d{1,2}\s*%", text)
    if len(set(discounts)) == 1:
        fields["discount_amount"] = re.sub(r"\s", "", discounts[0])
    date = re.search(r"\b\d{2}\.\d{2}\.\d{4}\s+\d{1,2}:\d{2}\b", text)
    if date:
        fields["print_datetime"] = date.group()
    # Do not assign arbitrary numbers to card/default prices without a label.
    for field, label in [
        ("price_default", r"без\s*карт\w*"),
        ("price_card", r"(?:по|с)\s*карт\w*"),
    ]:
        found = re.search(label + r"\s*[:\-]?\s*(\d{1,6}[.,]\d{2})", text, re.I)
        if found:
            fields[field] = found.group(1).replace(",", ".")
    codes = {value for value in re.findall(r"(?<!\d)\d{8,14}(?!\d)", text) if valid_gtin(value)}
    return fields, codes


def prominent_price(lines, height, width, confidence, options=None):
    """Red-card template heuristic; no implicit .00 when cents are missing."""
    options = {**PRICE_LAYOUT_DEFAULTS, **(options or {})}
    numbers = []
    for bbox, text, score in lines:
        token = text.strip().replace(",", ".")
        if score < confidence or not re.fullmatch(r"\d{1,5}(?:\.\d{2})?", token):
            continue
        left = min(point[0] for point in bbox)
        right = max(point[0] for point in bbox)
        top = min(point[1] for point in bbox)
        bottom = max(point[1] for point in bbox)
        numbers.append((bottom - top, token, left, right, top, bottom))
    large = [
        item
        for item in numbers
        if item[0] >= height * options["min_height_fraction"]
        and item[4] >= height * options["min_top_fraction"]
        and (item[2] + item[3]) / 2 >= width * options["min_center_x_fraction"]
    ]
    if not large:
        return ""
    rubles = max(large)
    if "." in rubles[1]:
        return rubles[1]
    cents = [
        item
        for item in numbers
        if len(item[1]) == 2
        and "." not in item[1]
        and item[0] < rubles[0] * options["max_cents_height_ratio"]
        and (item[2] + item[3]) / 2 > (rubles[2] + rubles[3]) / 2
        and rubles[4] - rubles[0] * options["cents_top_margin_ratio"]
        <= (item[4] + item[5]) / 2
        <= rubles[4] + rubles[0] * options["cents_bottom_margin_ratio"]
    ]
    return rubles[1] + "." + cents[0][1] if len(cents) == 1 else ""
