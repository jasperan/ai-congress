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


class _RebindingResolver:
    """Public on the first lookup, private afterwards (DNS rebinding)."""

    def __init__(self):
        self.calls = 0

    async def resolve(self, host, port=0, family=0):
        self.calls += 1
        ip = "93.184.216.34" if self.calls == 1 else "10.0.0.7"
        return [{"hostname": host, "host": ip, "port": port, "family": 2, "proto": 0, "flags": 0}]

    async def close(self):
        pass


async def test_resolver_rejects_rebound_private_address():
    from ai_congress.integrations.web_browser import PublicOnlyResolver

    inner = _RebindingResolver()
    resolver = PublicOnlyResolver(inner)
    assert (await resolver.resolve("rebind.example", 80))[0]["host"] == "93.184.216.34"
    with pytest.raises(UnsafeURLError):
        await resolver.resolve("rebind.example", 80)


async def test_fetch_connects_only_via_filtering_resolver(monkeypatch):
    """The connector used by fetch_url must refuse a host that rebinds to a private IP."""
    from ai_congress.integrations import web_browser as wb

    async def _ok(url):
        return None  # pre-check passes (first, public lookup)

    monkeypatch.setattr(wb, "assert_public_url", _ok)
    inner = _RebindingResolver()
    inner.calls = 1  # connect-time lookup returns the private address
    monkeypatch.setattr(wb.aiohttp, "ThreadedResolver", lambda: inner)
    result = await wb.WebBrowser(timeout=2).fetch_url("http://rebind.example/")
    assert result["success"] is False
    assert "non-public" in result["error"]
