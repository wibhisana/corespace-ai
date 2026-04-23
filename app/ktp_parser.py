"""Engine-agnostic parser for Indonesian KTP text.

Takes raw OCR output (from any engine — Tesseract, PaddleOCR, etc.) and
produces a structured dict of KTP fields with cross-validation and a
completeness score. Keeps OCR engines separated from extraction logic so
the same parsing rules evaluate every engine fairly.
"""

import re
from typing import Dict, Any, Optional, List


# Common OCR character confusions corrected when parsing NIK digits
_NIK_CHAR_CORRECTIONS = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "l": "1", "I": "1", "i": "1", "|": "1", "L": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "G": "6", "g": "6", "b": "6",
    "T": "7",
    "B": "8",
    "q": "9",
})

_AGAMA_VALUES: List[str] = [
    "ISLAM", "KRISTEN", "KATOLIK", "HINDU", "BUDHA", "BUDDHA", "KONGHUCU",
]
_STATUS_VALUES: List[str] = ["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"]
_KEWARGANEGARAAN_VALUES: List[str] = ["WNI", "WNA"]


class KtpParser:
    """Parse OCR text into structured Indonesian KTP fields.

    Public API:
        KtpParser.parse(raw_text)      -> dict with fields + confidence_score
        KtpParser.empty_result()       -> dict with all fields as None
    """

    # Content fields scored for completeness
    CONTENT_FIELDS: List[str] = [
        "nik", "nama", "tempat_tgl_lahir", "jenis_kelamin",
        "alamat", "rt_rw", "kel_desa", "kecamatan", "agama",
        "status_perkawinan", "pekerjaan", "kewarganegaraan",
        "berlaku_hingga",
    ]

    # ------------- public API -------------

    @classmethod
    def parse(cls, raw_text: str) -> Dict[str, Any]:
        """Parse OCR text into KTP fields plus a confidence_score sub-dict.

        Returns all 13 content fields (each Optional[str]) plus a nested
        ``confidence_score`` dict with ``is_nik_valid`` and
        ``data_completeness``. Does NOT include ``raw_text`` — callers
        attach that themselves if wanted.
        """
        if not raw_text or not raw_text.strip():
            return cls.empty_result()

        data: Dict[str, Any] = {
            "nik": cls._extract_nik(raw_text),
            "nama": cls._extract_nama(raw_text),
            "tempat_tgl_lahir": cls._extract_tempat_tgl_lahir(raw_text),
            "jenis_kelamin": cls._extract_jenis_kelamin(raw_text),
            "alamat": cls._extract_alamat(raw_text),
            "rt_rw": cls._extract_rt_rw(raw_text),
            "kel_desa": cls._extract_kel_desa(raw_text),
            "kecamatan": cls._extract_kecamatan(raw_text),
            "agama": cls._extract_agama(raw_text),
            "status_perkawinan": cls._extract_status_perkawinan(raw_text),
            "pekerjaan": cls._extract_pekerjaan(raw_text),
            "kewarganegaraan": cls._extract_kewarganegaraan(raw_text),
            "berlaku_hingga": cls._extract_berlaku_hingga(raw_text),
        }
        data["confidence_score"] = {
            "is_nik_valid": cls._validate_nik_dob(
                data["nik"], data["tempat_tgl_lahir"]
            ),
            "data_completeness": cls._calculate_completeness(data),
        }
        return data

    @classmethod
    def empty_result(cls) -> Dict[str, Any]:
        """Return a fully-null result with a zeroed confidence_score."""
        return {
            "nik": None, "nama": None, "tempat_tgl_lahir": None,
            "jenis_kelamin": None, "alamat": None, "rt_rw": None,
            "kel_desa": None, "kecamatan": None, "agama": None,
            "status_perkawinan": None, "pekerjaan": None,
            "kewarganegaraan": None, "berlaku_hingga": None,
            "confidence_score": {
                "is_nik_valid": False,
                "data_completeness": 0.0,
            },
        }

    # ------------- validation / scoring -------------

    @staticmethod
    def _validate_nik_dob(nik: Optional[str], tempat_tgl_lahir: Optional[str]) -> bool:
        """Cross-validate NIK's embedded DOB against extracted DOB string.

        NIK positions 6-11 encode DDMMYY. For female holders the DD
        component is stored as DD + 40 (a convention set by Dukcapil).
        """
        if not nik or len(nik) < 16 or not tempat_tgl_lahir:
            return False
        nik_16 = nik[:16]
        if not nik_16.isdigit():
            return False

        date_match = re.search(r'(\d{1,2})[-/](\d{1,2})[-/](\d{4})', tempat_tgl_lahir)
        if not date_match:
            return False

        try:
            d = int(date_match.group(1))
            m = int(date_match.group(2))
            y = int(date_match.group(3))
            nik_d = int(nik_16[6:8])
            nik_m = int(nik_16[8:10])
            nik_y = int(nik_16[10:12])
        except (ValueError, IndexError):
            return False

        if nik_d > 40:
            nik_d -= 40

        return nik_d == d and nik_m == m and nik_y == (y % 100)

    @classmethod
    def _calculate_completeness(cls, data: Dict[str, Any]) -> float:
        """Return percentage (0-100) of content fields that are not None."""
        if not cls.CONTENT_FIELDS:
            return 0.0
        filled = sum(1 for f in cls.CONTENT_FIELDS if data.get(f) is not None)
        return round(filled / len(cls.CONTENT_FIELDS) * 100, 2)

    # ------------- helpers -------------

    @staticmethod
    def _collect_after_label(text: str, label_re: re.Pattern) -> List[str]:
        """Return all strings that appear after the label.

        Handles three engine layouts:
        1. Tesseract same-line:   "Nama : BUDI SANTOSO"
        2. Paddle label+value:    "Nama" / "BUDI SANTOSO"
        3. Paddle floating colon: "Nama" / ":" / "BUDI SANTOSO"
        """
        results: List[str] = []
        lines = text.split('\n')
        # Lines that are only separators/noise, never a real value
        sep_only = re.compile(r'^[\s:=>\-_~|\\/.,]+$')

        for i, line in enumerate(lines):
            m = label_re.search(line)
            if not m:
                continue

            # 1. Try same-line capture first
            val = (m.group(1) or "").strip() if m.lastindex else ""

            # 2. If the "value" is empty or just separators, walk forward
            if not val or sep_only.match(val):
                for j in range(i + 1, min(i + 4, len(lines))):
                    nxt = lines[j].strip()
                    if not nxt or sep_only.match(nxt):
                        continue
                    val = nxt
                    break

            if not val:
                continue

            val = re.sub(r'^[^A-Za-z0-9]+', '', val)
            # Trim trailing decorator noise (any " -", " =", " ~" marks end of useful data)
            val = re.sub(r'\s+[=~_\-\\|].*$', '', val)
            val = val.strip()
            if val:
                results.append(val)
        return results

    # ------------- field extractors -------------

    @staticmethod
    def _extract_nik(text: str) -> Optional[str]:
        for line in text.split('\n'):
            for token in re.findall(r'[0-9A-Za-z|!]{14,20}', line):
                corrected = token.translate(_NIK_CHAR_CORRECTIONS)
                digits = re.sub(r'[^0-9]', '', corrected)
                if len(digits) >= 16:
                    return digits[:16]
        return None

    @staticmethod
    def _extract_nama(text: str) -> Optional[str]:
        """Extract the Nama value, tolerating messy Tesseract label lines.

        Tesseract garbles the 'Nama' label many ways across its multi-pass
        output:
            "| tama :MUCHAMMAD ABDUROHIM"
            "‘Hama = MUCHAMMAD ABDUROHIM a | i"
            'Waa =, "2. :MUCHAMMADABDUROHIM=- |'
        The old regex was anchored at ``^`` and therefore failed on any
        line with leading noise. The new strategy has two stages:

        Stage 1 — loose regex: ``\\b[A-Za-z|!]?AMA\\b`` matches any
        AMA-ending token at a word boundary (NAMA, TAMA, HAMA, and their
        one-letter-prefix variants). Because AGAMA / PERTAMA / UTAMA have
        a letter immediately before their inner 'AMA', the word boundary
        excludes them automatically. PaddleOCR's label-alone layout is
        handled by the look-ahead loop.

        Stage 2 — positional fallback: if Stage 1 finds nothing (label
        obliterated past recognition, as in the 'Waa' example), mine the
        lines that sit between a NIK row (16 digits) and the Tempat/Tgl
        Lahir row. On a KTP that band contains only the Nama row.
        """
        label_re = re.compile(
            r'\b[A-Za-z|!]?AMA\b\s*[:=>]*\s*(.*)', re.IGNORECASE
        )
        sep_only = re.compile(r'^[\s:=>\-_~|\\/.,]+$')
        lines = text.split('\n')
        candidates: List[str] = []

        def _clean(raw: str) -> str:
            cleaned = re.sub(r"[^A-Z\s]", "", raw.upper()).strip()
            cleaned = re.sub(r'\s+', ' ', cleaned)
            # Drop trailing 1-letter tokens (OCR noise like "a | i" → "A I")
            words = cleaned.split()
            while words and len(words[-1]) < 2:
                words.pop()
            return " ".join(words)

        # ---- Stage 1: AMA-label regex ----
        for i, line in enumerate(lines):
            stripped = line.strip()
            upper = stripped.upper()
            # Skip AGAMA lines even though \b should already exclude them —
            # cheap belt-and-braces against weirdly-spaced OCR artifacts.
            if 'AGAMA' in upper and 'NAMA' not in upper:
                continue
            m = label_re.search(stripped)
            if not m:
                continue

            raw = (m.group(1) or "").strip()
            if not raw or sep_only.match(raw):
                # Paddle layout: label on its own line; peek ahead for value.
                for j in range(i + 1, min(i + 4, len(lines))):
                    nxt = lines[j].strip()
                    if not nxt or sep_only.match(nxt):
                        continue
                    raw = nxt
                    break
            if not raw:
                continue

            cleaned = _clean(raw)
            if len(cleaned) >= 3:
                candidates.append(cleaned)

        if candidates:
            return max(candidates, key=len)

        # ---- Stage 2: positional fallback ----
        # For every NIK row, look in the ~5 lines that follow (stopping at
        # Tempat/Tgl Lahir) and treat whatever comes after the first ':' or
        # '=' as the candidate value. Multi-pass OCR output stacks several
        # NIK→Tempat bands, so we iterate over all of them.
        for i, line in enumerate(lines):
            if not re.search(r'\d{14,20}', line):
                continue
            for j in range(i + 1, min(i + 6, len(lines))):
                probe = lines[j].strip()
                if not probe:
                    continue
                if re.search(r'LAH[A-Za-z]{0,3}', probe, re.IGNORECASE):
                    break  # reached Tempat/Tgl Lahir; stop scanning
                if 'AGAMA' in probe.upper():
                    continue
                val_m = re.search(r'[:=]\s*(.+)$', probe)
                raw = val_m.group(1) if val_m else probe
                cleaned = _clean(raw)
                if len(cleaned) >= 3:
                    candidates.append(cleaned)

        return max(candidates, key=len) if candidates else None

    @classmethod
    def _extract_tempat_tgl_lahir(cls, text: str) -> Optional[str]:
        """Pick the candidate with a valid month (01-12)."""
        label_re = re.compile(r'LAH[A-Z]{0,3}\s*[:=>]*\s*(.*)', re.IGNORECASE)
        candidates = cls._collect_after_label(text, label_re)

        valid_candidates: List[str] = []
        for val in candidates:
            m = re.search(r'(\d{1,2})[-/](\d{1,2})[-/](\d{4})', val)
            if not m:
                continue
            day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not (1 <= month <= 12 and 1 <= day <= 31 and 1900 <= year <= 2100):
                continue
            place_m = re.match(r'([A-Za-z][A-Za-z\s]+?)[,\s]*\d', val)
            place = place_m.group(1).strip().upper() if place_m else ""
            formatted = f"{place}, {day:02d}-{month:02d}-{year}" if place else f"{day:02d}-{month:02d}-{year}"
            valid_candidates.append(formatted)

        if valid_candidates:
            return max(valid_candidates, key=len)
        return candidates[0] if candidates else None

    @staticmethod
    def _extract_jenis_kelamin(text: str) -> Optional[str]:
        upper = text.upper()
        if re.search(r'LAKI[-\s]*LAKI', upper):
            return "LAKI-LAKI"
        if re.search(r'\bPEREMPUAN\b', upper):
            return "PEREMPUAN"
        return None

    @classmethod
    def _extract_alamat(cls, text: str) -> Optional[str]:
        label_re = re.compile(r'\bAlamat\b[^:=>\n]{0,5}[:=>]*\s*(.*)', re.IGNORECASE)
        raw_candidates = cls._collect_after_label(text, label_re)
        if not raw_candidates:
            return None

        cleaned_candidates: List[str] = []
        for val in raw_candidates:
            words = val.split()
            while words:
                last = words[-1]
                if last.islower() or (len(last) < 3 and not last.isdigit() and not last.isupper()):
                    words.pop()
                else:
                    break
            trimmed = " ".join(words).strip()
            if len(trimmed) >= 3:
                cleaned_candidates.append(trimmed)

        if not cleaned_candidates:
            return None

        def score(s: str) -> float:
            s_upper = s.upper()
            bonus = 15 if re.search(r'NO\s*\.\s*\d', s_upper) else 0
            useful = sum(1 for c in s if c.isalnum() or c in " .,/")
            noise = len(s) - useful
            lower = sum(1 for c in s if c.islower())
            return useful + bonus - noise * 2 - lower

        return max(cleaned_candidates, key=score)

    @staticmethod
    def _extract_rt_rw(text: str) -> Optional[str]:
        """Find RT/RW: 3 digits + 3 digits, optional separator.

        Paddle often splits label and value across lines, so if an ``RT``
        label line has no digits, we peek at the next few lines.
        """
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if not re.search(r'\bRT\b', line, re.IGNORECASE):
                continue
            m = re.search(r'(\d{3})\s*[/\\|]?\s*(\d{3})', line)
            if m:
                return f"{m.group(1)}/{m.group(2)}"
            for j in range(i + 1, min(i + 4, len(lines))):
                m = re.search(r'(\d{3})\s*[/\\|]?\s*(\d{3})', lines[j])
                if m:
                    return f"{m.group(1)}/{m.group(2)}"
        for line in lines:
            m = re.search(r'(\d{3})\s*[/\\|]\s*(\d{3})', line)
            if m:
                return f"{m.group(1)}/{m.group(2)}"
        return None

    @classmethod
    def _extract_kel_desa(cls, text: str) -> Optional[str]:
        label_re = re.compile(r'Kel\s*[/.,\-]?\s*Desa\s*[:=>]*\s*(.*)', re.IGNORECASE)
        candidates = cls._collect_after_label(text, label_re)
        cleaned_candidates: List[str] = []
        for val in candidates:
            cleaned = re.sub(r"[^A-Za-z\s]", " ", val).strip().upper()
            cleaned = re.sub(r'\s+', ' ', cleaned)
            if len(cleaned) >= 3:
                cleaned_candidates.append(cleaned)
        return max(cleaned_candidates, key=len) if cleaned_candidates else None

    @classmethod
    def _extract_kecamatan(cls, text: str) -> Optional[str]:
        label_re = re.compile(r'Kecamatan\s*[:=>]*\s*(.*)', re.IGNORECASE)
        candidates = cls._collect_after_label(text, label_re)
        cleaned_candidates: List[str] = []
        for val in candidates:
            cleaned = re.sub(r"[^A-Za-z\s]", " ", val).strip().upper()
            cleaned = re.sub(r'\s+', ' ', cleaned)
            if len(cleaned) >= 3:
                cleaned_candidates.append(cleaned)
        return max(cleaned_candidates, key=len) if cleaned_candidates else None

    @staticmethod
    def _extract_agama(text: str) -> Optional[str]:
        """Match label + known agama value; fall back to any known keyword."""
        label_re = re.compile(r'[A4@]\s*[Gg6]\s*[Aa]\s*[Mm]\s*[Aa]\s*[:=>]*\s*(.*)', re.IGNORECASE)
        sep_only = re.compile(r'^[\s:=>\-_~|\\/.,]+$')
        lines = text.split('\n')
        for i, line in enumerate(lines):
            m = label_re.search(line)
            if not m:
                continue
            after = (m.group(1) or "").strip()
            if not after or sep_only.match(after):
                for j in range(i + 1, min(i + 4, len(lines))):
                    nxt = lines[j].strip()
                    if not nxt or sep_only.match(nxt):
                        continue
                    after = nxt
                    break
            after = after.upper()
            for religion in _AGAMA_VALUES:
                if re.search(rf'\b{religion}\b', after):
                    return "BUDDHA" if religion == "BUDHA" else religion

        upper = text.upper()
        for religion in _AGAMA_VALUES:
            if re.search(rf'\b{religion}\b', upper):
                return "BUDDHA" if religion == "BUDHA" else religion
        return None

    @staticmethod
    def _extract_status_perkawinan(text: str) -> Optional[str]:
        upper = text.upper()
        # \s* tolerates missing space ("BELUMKAWIN"); trailing \b dropped
        # because '_' counts as word char and breaks boundary detection.
        for status in sorted(_STATUS_VALUES, key=len, reverse=True):
            pattern = status.replace(" ", r"\s*")
            if re.search(rf'\b{pattern}', upper):
                return status
        return None

    @classmethod
    def _extract_pekerjaan(cls, text: str) -> Optional[str]:
        label_re = re.compile(r'Pekerj[a-zA-Z]*[^:=>\n]{0,5}[:=>]*\s*(.*)', re.IGNORECASE)
        candidates = cls._collect_after_label(text, label_re)
        cleaned_candidates: List[str] = []
        for val in candidates:
            cleaned = re.sub(r"[^A-Za-z/\s]", " ", val).strip().upper()
            cleaned = re.sub(r'\s+', ' ', cleaned)
            cleaned = re.split(r'\s+KOTA\s+', cleaned)[0].strip()
            if len(cleaned) >= 3:
                cleaned_candidates.append(cleaned)
        if not cleaned_candidates:
            return None
        with_slash = [c for c in cleaned_candidates if '/' in c]
        if with_slash:
            return max(with_slash, key=len)
        return max(cleaned_candidates, key=len)

    @classmethod
    def _extract_kewarganegaraan(cls, text: str) -> Optional[str]:
        label_re = re.compile(r'Kewarganegaraan\s*[:=>]*\s*(.*)', re.IGNORECASE)
        for val in cls._collect_after_label(text, label_re):
            upper = val.upper()
            for kw in _KEWARGANEGARAAN_VALUES:
                if re.search(rf'\b{kw}\b', upper):
                    return kw
        upper = text.upper()
        for kw in _KEWARGANEGARAAN_VALUES:
            if re.search(rf'\b{kw}\b', upper):
                return kw
        return None

    @classmethod
    def _extract_berlaku_hingga(cls, text: str) -> Optional[str]:
        # "SEUMUR" on a KTP always means "SEUMUR HIDUP" — fast path because
        # the "HIDUP" half is often mangled by OCR (e.g. "TupuP").
        if "SEUMUR" in text.upper():
            return "SEUMUR HIDUP"
        label_re = re.compile(r'Berlaku\s+H[a-z]{0,5}\s*[:=>]*\s*(.+)', re.IGNORECASE)
        for val in cls._collect_after_label(text, label_re):
            date_m = re.search(r'(\d{1,2})[-/](\d{1,2})[-/](\d{4})', val)
            if date_m:
                d, mo, y = int(date_m.group(1)), int(date_m.group(2)), int(date_m.group(3))
                if 1 <= mo <= 12 and 1 <= d <= 31:
                    return f"{d:02d}-{mo:02d}-{y}"
        return None
