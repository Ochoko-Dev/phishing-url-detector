from src.features.extract_features import FeatureExtractor as F


def feats(url):
    return F.extract_features(url)


def test_official_subdomain_is_not_mismatch():
    f = feats("https://ke.kcbgroup.com/")
    assert f["brand_present"] == 1 and f["brand_domain_mismatch"] == 0


def test_official_www_is_not_mismatch():
    f = feats("https://www.absabank.co.ke/")
    assert f["brand_present"] == 1 and f["brand_domain_mismatch"] == 0


def test_impersonation_is_mismatch():
    f = feats("http://absa-online-token-verify.com/login")
    assert f["brand_present"] == 1 and f["brand_domain_mismatch"] == 1


def test_hyphenated_coopbank_is_detected():
    f = feats("http://co-opbank-secure-login.com")
    assert f["brand_present"] == 1 and f["brand_domain_mismatch"] == 1


def test_official_domain_as_prefix_of_lookalike_is_mismatch():
    f = feats("http://kcbgroup.com.evil.xyz/login")
    assert f["brand_domain_mismatch"] == 1


def test_coop_tld_and_ordinary_words_are_not_brands():
    for url in ["https://www.greenehillfood.coop", "https://www.iabsa.net",
                "https://www.coopertype.org"]:
        assert feats(url)["brand_present"] == 0


def test_subdomain_count_handles_co_ke():
    assert feats("https://absabank.co.ke/")["subdomain_count"] == 0
    assert feats("https://www.absabank.co.ke/")["subdomain_count"] == 1
    assert feats("https://example.com/")["subdomain_count"] == 0
    assert feats("https://www.example.com/")["subdomain_count"] == 1


def test_malformed_url_does_not_crash():
    f = feats("http://[abc")
    assert len(f) == 18
