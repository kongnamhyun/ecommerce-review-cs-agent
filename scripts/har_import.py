"""Read saved Musinsa review responses from a local HAR; no network access."""

import base64
import binascii
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit


# The same review endpoint can be recorded under different Musinsa subdomains.
# Match complete DNS labels, never a lookalike domain or a substring of a URL.
MUSINSA_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*musinsa\.com\Z")
MAX_BYTES = 96 * 1024 * 1024
FIELDS = ("product_id", "page", "review_id", "review_text")
NUMBER = re.compile(r"[1-9][0-9]{0,39}\Z")
PAGE = re.compile(r"(?:0|[1-9][0-9]{0,8})\Z")


@dataclass(frozen=True)
class Capture:
    product: str
    total: int
    total_pages: int
    pages: tuple[int, ...]
    rows: tuple[tuple[int, str, str], ...]

    @property
    def complete(self):
        return len(self.pages) == self.total_pages and len(self.rows) == self.total

    def write_csv(self, path):
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows((self.product, page, key, text) for page, key, text in self.rows)


def read_har(path: Path) -> Capture:
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("HAR가 96 MiB를 넘습니다. 관련 없는 요청을 제외하고 다시 저장하거나 CSV를 사용해 주세요.")
        return parse_entries(json.loads(raw.decode("utf-8-sig"))["log"]["entries"])
    except (json.JSONDecodeError, UnicodeError, KeyError, TypeError, binascii.Error, RecursionError):
        raise ValueError("무신사 후기 응답이 들어 있는 올바른 HAR 파일을 선택해 주세요.") from None


def parse_entries(entries) -> Capture:
    if not isinstance(entries, list):
        raise ValueError("올바른 HAR 요청 목록이 없습니다.")
    pages = {}
    capture_identity = None
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("request"), dict):
            continue
        url = entry["request"].get("url")
        if not isinstance(url, str):
            continue
        try:
            address = urlsplit(url)
            if (address.scheme != "https" or not MUSINSA_HOST.fullmatch(address.hostname or "")
                    or not address.path.endswith("/list") or "/review" not in address.path):
                continue
            query = parse_qs(address.query, max_num_fields=100)
        except ValueError:
            continue
        if "goodsNo" not in query or "page" not in query:
            continue
        response = entry.get("response")
        if not isinstance(response, dict) or response.get("status") != 200:
            continue
        content = response.get("content")
        if not isinstance(content, dict) or not content.get("text"):
            continue
        body = content["text"]
        if content.get("encoding") == "base64":
            body = base64.b64decode(body, validate=True).decode("utf-8-sig")
        elif content.get("encoding") not in (None, ""):
            raise ValueError("지원하지 않는 HAR 후기 응답 인코딩입니다.")
        payload = json.loads(body)
        if not isinstance(payload, dict) or not isinstance(payload.get("meta"), dict):
            raise ValueError("HAR에서 후기 응답 형식을 확인할 수 없습니다.")
        if payload["meta"].get("result") != "SUCCESS":
            continue
        product, page = query["goodsNo"], query["page"]
        if len(product) != 1 or len(page) != 1 or not NUMBER.fullmatch(product[0]) or not PAGE.fullmatch(page[0]):
            raise ValueError("HAR의 상품 번호 또는 후기 페이지 번호가 올바르지 않습니다.")
        product, page = product[0], int(page[0])
        data = payload["data"]
        page_info = data["page"]
        total, count = data["total"], page_info["totalPages"]
        if (type(total) is not int or type(count) is not int or not 0 < count <= total
                or type(page_info["page"]) is not int or page_info["page"] != page or page >= count):
            raise ValueError("HAR의 전체 후기 수 또는 요청·응답 페이지 번호가 올바르지 않습니다.")
        sorting = {k: tuple(v) for k, v in query.items() if re.search(r"sort|filter|^(size|limit)$", k, re.I)}
        identity = (product, total, count, sorting)
        if capture_identity is not None and identity != capture_identity:
            raise ValueError("HAR에 다른 상품, 정렬 조건 또는 집계 시점이 섞여 있습니다. 한 조건으로 다시 저장해 주세요.")
        capture_identity = identity
        items = data["list"]
        if not isinstance(items, list) or not items:
            raise ValueError("HAR에 후기가 없는 페이지가 있습니다.")
        rows = []
        for item in items:
            key, product_id, text = str(item["no"]), str(item["goods"]["goodsNo"]), item["content"]
            if not NUMBER.fullmatch(key) or product_id != product or not isinstance(text, str) or not text.strip():
                raise ValueError("HAR에 후기 ID·본문이 비었거나 다른 상품의 후기가 섞여 있습니다.")
            rows.append((page, key, text))
        if page in pages and pages[page] != rows:
            raise ValueError("HAR에 같은 페이지의 서로 다른 응답이 있습니다. 한 조건으로 다시 저장해 주세요.")
        pages[page] = rows
    if capture_identity is None or not pages:
        raise ValueError("HAR에 무신사 후기 응답 본문이 없습니다. 후기 페이지를 불러온 뒤 응답 본문이 포함된 HAR를 선택해 주세요.")
    product, total, count, _ = capture_identity
    selected = tuple(sorted(pages))
    rows = tuple(row for page in selected for row in pages[page])
    if len(rows) > total or len({key for _, key, _ in rows}) != len(rows):
        raise ValueError("HAR에 중복 후기가 있거나 수집 건수가 표시된 전체 후기 수보다 많습니다.")
    return Capture(product, total, count, selected, rows)
