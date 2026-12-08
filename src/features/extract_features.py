import re
import math
from urllib.parse import urlparse

try:
    import Levenshtein
    def _lev(a, b):
        return Levenshtein.distance(a, b)
except ImportError:
    def _lev(a, b):
        if len(a) < len(b):
            a, b = b, a
        if len(b) == 0:
            return len(a)
        previous_row = range(len(b) + 1)
        for i, c1 in enumerate(a):
            current_row = [i + 1]
            for j, c2 in enumerate(b):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]


class FeatureExtractor:
    """
    Extracts lexical, structural, and brand-impersonation features
    from raw URL strings. No network calls, no external lookups.
    """

    # Distinctive brand names: matched anywhere inside a host label
    # (after removing hyphens/underscores, so 'co-opbank' -> 'coopbank').
    SUBSTRING_BRANDS = [
        "safaricom", "mpesa", "stanbic", "familybank",
        "coopbank", "cooperativebank", "equitybank", "equitygroup"
    ]

    # Short or generic brand names: matched only as a whole hyphen-separated
    # word, or at the very start of a label ('kcbgroup'), never inside other
    # words ('iabsa', 'scoop', 'cooper').
    TOKEN_BRANDS = ["kcb", "absa", "ncba", "dtb", "equity"]

    KENYAN_BRANDS = SUBSTRING_BRANDS + TOKEN_BRANDS

    # Generic TLD/suffix fragments excluded from per-label brand comparison.
    GENERIC_LABELS = {
        "com", "co", "ke", "org", "net", "info", "xyz", "top", "go",
        "io", "biz", "online", "app"
    }

    # Two-part public suffixes, so 'absabank.co.ke' is not counted as
    # having a subdomain.
    SECOND_LEVEL_SUFFIXES = {
        "co.ke", "or.ke", "go.ke", "ac.ke", "ne.ke", "sc.ke", "me.ke",
        "mobi.ke", "info.ke", "co.uk", "org.uk", "ac.uk", "com.ng",
        "co.za", "co.tz", "co.ug", "com.au", "co.in"
    }

    # Canonical official domains. A host is official if it equals one of
    # these or is a subdomain of one of these.
    OFFICIAL_DOMAINS = {
        "equitygroupholdings.com", "equityonline.equitygroupholdings.com",
        "kcbgroup.com", "co-opbank.co.ke", "i-bank.co-opbank.co.ke",
        "absabank.co.ke", "ncbagroup.com", "familybank.co.ke",
        "stanbicbank.co.ke", "dtbafrica.com", "dtbk.dtbafrica.com", "safaricom.co.ke"
    }

    @staticmethod
    def calculate_entropy(text):
        if not text:
            return 0.0
        entropy = 0.0
        length = len(text)
        frequencies = {char: text.count(char) for char in set(text)}
        for count in frequencies.values():
            p = count / length
            entropy -= p * math.log2(p)
        return round(entropy, 4)

    @staticmethod
    def _parse(url_str):
        """Return (host, path). Host has no port or user info. Never raises."""
        lowered = url_str.lower()
        if lowered.startswith(('http://', 'https://')):
            candidate = url_str
        else:
            candidate = 'http://' + url_str
        try:
            parsed = urlparse(candidate)
            host = (parsed.hostname or '').lower()
            path = parsed.path
        except ValueError:
            rest = candidate.split('://', 1)[1]
            netloc = re.split(r'[/?#]', rest, maxsplit=1)[0]
            host = netloc.split('@')[-1].split(':')[0].lower()
            path = ''
        return host, path

    @classmethod
    def _meaningful_labels(cls, host):
        return [lbl for lbl in host.lower().split('.')
                if lbl and lbl not in cls.GENERIC_LABELS]

    @classmethod
    def _subdomain_count(cls, host, is_ip):
        if is_ip or not host:
            return 0
        parts = host.split('.')
        suffix_len = 2 if '.'.join(parts[-2:]) in cls.SECOND_LEVEL_SUFFIXES else 1
        return max(len(parts) - suffix_len - 1, 0)

    @classmethod
    def is_official_host(cls, host):
        h = host.lower().split(':')[0]
        return any(h == d or h.endswith('.' + d) for d in cls.OFFICIAL_DOMAINS)

    @classmethod
    def brand_in_domain(cls, domain):
        """1 if a Kenyan brand appears in the host as a distinctive name or
        as a whole word / label prefix (not inside unrelated words)."""
        host = domain.lower().split(':')[0]
        for label in cls._meaningful_labels(host):
            joined = label.replace('-', '').replace('_', '')
            tokens = [t for t in re.split(r'[-_]', label) if t]
            for brand in cls.SUBSTRING_BRANDS:
                if brand in joined:
                    return 1
            for brand in cls.TOKEN_BRANDS:
                if brand in tokens or joined.startswith(brand):
                    return 1
        return 0

    @classmethod
    def brand_distance(cls, domain):
        """0 if a brand is present; otherwise the smallest Levenshtein
        distance between any label (or hyphen-separated word) and a brand.
        Small non-zero values indicate typosquatting. 99 if no labels."""
        host = domain.lower().split(':')[0]
        labels = cls._meaningful_labels(host)
        if not labels:
            return 99
        if cls.brand_in_domain(host):
            return 0
        candidates = set()
        for label in labels:
            candidates.add(label)
            candidates.add(label.replace('-', '').replace('_', ''))
            candidates.update(t for t in re.split(r'[-_]', label) if t)
        return min(_lev(c, b) for c in candidates for b in cls.KENYAN_BRANDS)

    @classmethod
    def brand_domain_mismatch(cls, domain):
        """1 if a brand name is present but the host is neither an official
        domain nor a subdomain of one: 'mentions a bank, isn't the bank'."""
        host = domain.lower().split(':')[0]
        if not cls.brand_in_domain(host):
            return 0
        return 0 if cls.is_official_host(host) else 1

    @classmethod
    def extract_features(cls, url):
        url_str = str(url).strip()
        host, path = cls._parse(url_str)

        url_length = len(url_str)
        domain_length = len(host)
        path_length = len(path)

        count_dots = url_str.count('.')
        count_hyphens = url_str.count('-')
        count_at = url_str.count('@')
        count_question = url_str.count('?')
        count_equal = url_str.count('=')
        count_slash = url_str.count('/')
        count_digits = sum(c.isdigit() for c in url_str)

        digit_ratio = round(count_digits / url_length, 4) if url_length > 0 else 0.0
        domain_entropy = cls.calculate_entropy(host)

        ip_pattern = r'^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$'
        is_ip = 1 if re.match(ip_pattern, host) else 0

        subdomain_count = cls._subdomain_count(host, is_ip)

        uses_https = 1 if url_str.lower().startswith('https://') else 0

        suspicious_keywords = ['login', 'verify', 'update', 'account', 'banking',
                                'secure', 'vooma', 'pesa', 'unblock', 'portal']
        has_suspicious_keyword = 1 if any(kw in url_str.lower() for kw in suspicious_keywords) else 0

        min_brand_distance = cls.brand_distance(host)
        brand_present = cls.brand_in_domain(host)
        brand_mismatch = cls.brand_domain_mismatch(host)

        return {
            'url_length': url_length,
            'domain_length': domain_length,
            'path_length': path_length,
            'count_dots': count_dots,
            'count_hyphens': count_hyphens,
            'count_at': count_at,
            'count_question': count_question,
            'count_equal': count_equal,
            'count_slash': count_slash,
            'digit_ratio': digit_ratio,
            'domain_entropy': domain_entropy,
            'is_ip': is_ip,
            'subdomain_count': subdomain_count,
            'uses_https': uses_https,
            'has_suspicious_keyword': has_suspicious_keyword,
            'min_brand_distance': min_brand_distance,
            'brand_present': brand_present,
            'brand_domain_mismatch': brand_mismatch
        }
