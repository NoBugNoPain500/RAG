"""Nạp ontology.yaml và chuẩn hóa tên gọi."""
import re
import unicodedata
from pathlib import Path

import yaml

FILE = Path(__file__).with_name("ontology.yaml")
# Hai kiểu đặt dấu thanh: "hoà" và "hòa", "thuỷ" và "thủy".
_TONE_PAIRS = {a: b for old, new in (("oà oá oả oã oạ", "òa óa ỏa õa ọa"),
                                     ("oè oé oẻ oẽ oẹ", "òe óe ỏe õe ọe"),
                                     ("uỳ uý uỷ uỹ uỵ", "ùy úy ủy ũy ụy"))
               for a, b in zip(old.split(), new.split())}
_TONE = re.compile("(" + "|".join(_TONE_PAIRS) + r")(?!\w)")


def normalize(text):
    """Khóa so sánh: bỏ khác biệt về hoa/thường, dấu câu, khoảng trắng, kiểu đặt dấu."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = _TONE.sub(lambda m: _TONE_PAIRS[m[1]], text)
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)  # 250.000 và 250,000
    return " ".join(re.findall(r"\d+(?:[.,/]\d+)*%?|[^\W_]+", text))


def has_phrase(text, phrase):
    return f" {phrase} " in f" {text} "


class Ontology:
    def __init__(self, data=None):
        d = data or yaml.safe_load(FILE.read_text(encoding="utf-8"))
        self.data = d
        self.entity_types, self.relation_types = d["entity_types"], d["relation_types"]
        self.relation_aliases = d["relation_aliases"]
        for name in self.relation_types:
            if not re.fullmatch(r"[A-Z][A-Z_]*", name):
                raise ValueError(f"tên quan hệ không hợp lệ: {name}")
        self.prefixes = sorted(map(normalize, d["strip_prefixes"]), key=len, reverse=True)
        self.aliases, self.names = self._alias_map(d["aliases"])
        self.doc_aliases = {}
        for doc, table in d["document_aliases"].items():
            self.doc_aliases[doc], names = self._alias_map(table)
            self.names.update(names)
        self.contrasts = [list(map(normalize, g)) for g in d["contrast_groups"]]
        self.negations = list(map(normalize, d["negations"]))
        self.priority = d["source_priority"]
        self.never = {frozenset(map(self.base_key, p)) for p in d["never_merge"]}

    def _alias_map(self, table):
        keys, names = {}, {}
        for name, others in table.items():
            key = self.base_key(name)
            names[key] = name
            for alias in [name, *others]:
                if keys.setdefault(self.base_key(alias), key) != key:
                    raise ValueError(f"ontology.yaml: '{alias}' là tên gọi khác của hai thực thể")
        return keys, names

    def base_key(self, name):
        key = normalize(name)
        for p in self.prefixes:
            if key.startswith(p + " "):
                key = key[len(p) + 1:]
                break
        return key

    def key(self, name, document_id):
        """Khóa thực thể: tên riêng của tài liệu, rồi tên chung, rồi chính nó."""
        key = self.base_key(name)
        return self.doc_aliases.get(document_id, {}).get(key) or self.aliases.get(key, key)

    def conflict(self, a, b):
        """Lý do không được gộp hai khóa, hoặc None."""
        if frozenset((a, b)) in self.never:
            return "có trong never_merge"
        if re.findall(r"\d+(?:[.,/]\d+)*", a) != re.findall(r"\d+(?:[.,/]\d+)*", b):
            return "khác con số"
        if {n for n in self.negations if has_phrase(a, n)} != {n for n in self.negations if has_phrase(b, n)}:
            return "khác nhau ở từ phủ định"
        for group in self.contrasts:
            x = {g for g in group if has_phrase(a, g)}
            y = {g for g in group if has_phrase(b, g)}
            if x and y and x != y:
                return f"đối lập: {'/'.join(sorted(x))} và {'/'.join(sorted(y))}"
        if a in self.names and b in self.names:
            return "là hai tên chuẩn khác nhau trong ontology"
        return None

    def relation(self, name):
        """(loại chuẩn, có đảo chiều không, có nhận ra tên không)."""
        name = re.sub(r"\W+", "_", str(name).strip().upper())
        if name in self.relation_types:
            return name, False, True
        alias = self.relation_aliases.get(name)
        if alias:
            return alias["type"], bool(alias.get("inverse")), True
        return "RELATED_TO", False, False

    def senseless(self, relation, source_type, target_type):
        return (target_type in self.relation_types[relation].get("never_to", ())
                and not self.fits(relation, target_type, source_type))

    def fits(self, relation, source_type, target_type):
        r = self.relation_types[relation]
        return ((not r.get("from") or source_type in r["from"])
                and (not r.get("to") or target_type in r["to"]))
