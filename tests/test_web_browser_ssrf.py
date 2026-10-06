"""SSRF guard for the /api/browse fetcher."""
import pytest

from ai_congress.integrations.web_browser import WebBrowser, assert_public_url, UnsafeURLError


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/",
    "http://localhost/",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "file:///etc/passwd",
    "ftp://example.com/",
])
async def test_non_public_urls_rejected(url):
    with pytest.raises(UnsafeURLError):
        await assert_public_url(url)


async def test_public_ip_literal_allowed():
    await assert_public_url("http://93.184.216.34/")


async def test_fetch_url_reports_blocked_target_without_connecting():
    result = await WebBrowser(timeout=1).fetch_url("http://127.0.0.1:9/")
    assert result["success"] is False
    assert "non-public" in result["error"]
