"""
Web Browsing Module
Fetches and parses web page content for RAG
"""
import ipaddress
import logging
import socket
from typing import Optional, Dict, Any
from urllib.parse import urljoin, urlparse
import asyncio
import aiohttp
from aiohttp.abc import AbstractResolver
from bs4 import BeautifulSoup
import trafilatura

logger = logging.getLogger(__name__)

MAX_REDIRECTS = 5


class UnsafeURLError(ValueError):
    """Raised when a URL targets a non-public host (SSRF guard)."""


async def assert_public_url(url: str) -> None:
    """Reject non-http(s) URLs and hosts resolving to private/loopback/link-local space.

    The API exposes URL fetching to callers, so without this guard it is a
    server-side request forgery primitive (cloud metadata, localhost services).
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError(f"Unsupported URL scheme: {parsed.scheme or '(none)'}")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("URL has no host")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as e:
        raise UnsafeURLError(f"Cannot resolve host {host}: {e}") from e
    for info in infos:
        _assert_global(info[4][0], host)


# IPv6 prefixes that embed an IPv4 address in the low 32 bits. ``is_global``
# reports several of them as public even when the embedded IPv4 is loopback.
_EMBEDDED_V4_PREFIXES = (
    ipaddress.ip_network("::/96"),            # IPv4-compatible (deprecated)
    ipaddress.ip_network("::ffff:0:0:0/96"),  # IPv4-translated (SIIT)
    ipaddress.ip_network("64:ff9b::/96"),     # NAT64
    ipaddress.ip_network("64:ff9b:1::/48"),   # local-use NAT64
)


def _is_public(addr) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped:
            return _is_public(addr.ipv4_mapped)
        if addr.sixtofour:
            return _is_public(addr.sixtofour)
        if addr.teredo:
            return _is_public(addr.teredo[0]) and _is_public(addr.teredo[1])
        if any(addr in net for net in _EMBEDDED_V4_PREFIXES):
            return _is_public(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF))
    return addr.is_global


def _assert_global(address: str, host: str) -> None:
    addr = ipaddress.ip_address(address.split("%")[0])
    if not _is_public(addr):
        raise UnsafeURLError(f"Refusing to fetch non-public address {addr} for host {host}")


class PublicOnlyResolver(AbstractResolver):
    """aiohttp resolver that only ever hands out globally routable addresses.

    ``assert_public_url`` resolves once up front, but aiohttp resolves again
    when it connects, so a DNS-rebinding host could answer public first and
    private second. Filtering inside the connector's own resolver pins the
    connection to validated IPs (SNI/Host still use the original hostname).
    """

    def __init__(self, inner: Optional[AbstractResolver] = None):
        self._inner = inner or aiohttp.ThreadedResolver()

    async def resolve(self, host, port=0, family=socket.AF_INET):
        results = await self._inner.resolve(host, port, family)
        for r in results:
            _assert_global(r["host"], host)
        if not results:
            raise UnsafeURLError(f"No addresses for host {host}")
        return results

    async def close(self) -> None:
        await self._inner.close()


class WebBrowser:
    """Fetch and parse web page content"""
    
    def __init__(self, timeout: int = 10):
        """
        Initialize web browser
        
        Args:
            timeout: Request timeout in seconds
        """
        self.timeout = timeout
        logger.info("Web browser initialized")
    
    async def fetch_url(
        self,
        url: str,
        extract_clean_text: bool = True
    ) -> Dict[str, Any]:
        """
        Fetch and parse URL content
        
        Args:
            url: URL to fetch
            extract_clean_text: Use trafilatura for clean text extraction
            
        Returns:
            Dictionary with page content and metadata
        """
        try:
            logger.info(f"Fetching URL: {url}")
            
            # Fetch page, validating every redirect hop against the SSRF guard
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            current = url
            connector = aiohttp.TCPConnector(resolver=PublicOnlyResolver())
            async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
                for _ in range(MAX_REDIRECTS + 1):
                    await assert_public_url(current)
                    async with session.get(current, allow_redirects=False) as response:
                        if response.status in (301, 302, 303, 307, 308):
                            location = response.headers.get('Location')
                            if not location:
                                return {
                                    'success': False,
                                    'error': f'HTTP {response.status} without Location',
                                    'url': url
                                }
                            current = urljoin(current, location)
                            continue
                        if response.status != 200:
                            return {
                                'success': False,
                                'error': f'HTTP {response.status}',
                                'url': url
                            }

                        html = await response.text()
                        content_type = response.headers.get('Content-Type', '')
                        break
                else:
                    return {
                        'success': False,
                        'error': 'Too many redirects',
                        'url': url
                    }

            # Parse with BeautifulSoup
            soup = BeautifulSoup(html, 'html.parser')
            
            # Extract title
            title = soup.title.string if soup.title else url
            
            # Extract clean text
            if extract_clean_text:
                # Use trafilatura for better text extraction
                text = await asyncio.to_thread(
                    trafilatura.extract,
                    html,
                    include_comments=False,
                    include_tables=True
                )
                
                if not text:
                    # Fallback to basic extraction
                    text = soup.get_text(separator='\n', strip=True)
            else:
                text = soup.get_text(separator='\n', strip=True)
            
            # Extract metadata
            metadata = {
                'url': url,
                'title': title,
                'content_type': content_type
            }
            
            # Extract meta description
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                metadata['description'] = meta_desc['content']
            
            logger.info(f"Successfully fetched and parsed: {url}")
            
            return {
                'success': True,
                'url': url,
                'title': title,
                'text': text,
                'metadata': metadata
            }
            
        except asyncio.TimeoutError:
            logger.error(f"Timeout fetching URL: {url}")
            return {
                'success': False,
                'error': 'Timeout',
                'url': url
            }
        except Exception as e:
            logger.error(f"Error fetching URL {url}: {e}")
            return {
                'success': False,
                'error': str(e),
                'url': url
            }
    
    async def fetch_multiple_urls(
        self,
        urls: list[str],
        extract_clean_text: bool = True
    ) -> list[Dict[str, Any]]:
        """
        Fetch multiple URLs concurrently
        
        Args:
            urls: List of URLs to fetch
            extract_clean_text: Use trafilatura for clean text
            
        Returns:
            List of results
        """
        tasks = [self.fetch_url(url, extract_clean_text) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions
        valid_results = []
        for result in results:
            if isinstance(result, dict):
                valid_results.append(result)
            else:
                logger.error(f"Exception in fetch_multiple_urls: {result}")
        
        return valid_results


# Global singleton instance
_web_browser = None


def get_web_browser(timeout: int = 10) -> WebBrowser:
    """
    Get or create singleton web browser
    
    Args:
        timeout: Request timeout
        
    Returns:
        WebBrowser instance
    """
    global _web_browser
    
    if _web_browser is None:
        _web_browser = WebBrowser(timeout)
    
    return _web_browser

