from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import os
import os.path as op
import threading
from urllib import request
from urllib.error import URLError

import pytest

from mne.utils import (_fetch_file, requires_good_network, catch_logging,
                       sizeof_fmt, hashfunc)
from mne.utils.fetching import (_SafeHTTPRedirectHandler, _url_to_local_path,
                                _build_http_opener)


@pytest.mark.timeout(60)
@requires_good_network
@pytest.mark.parametrize('url', (
    'https://raw.githubusercontent.com/mne-tools/mne-python/master/README.rst',
))
def test_fetch_file(url, tmpdir):
    """Test URL retrieval."""
    tempdir = str(tmpdir)
    archive_name = op.join(tempdir, "download_test")
    with catch_logging() as log:
        _fetch_file(url, archive_name, timeout=30., verbose=True)
    log = log.getvalue()
    assert ', resuming at' not in log
    with open(archive_name, 'rb') as fid:
        data = fid.read()
    stop = len(data) // 2
    assert 0 < stop < len(data)
    with open(archive_name + '.part', 'wb') as fid:
        fid.write(data[:stop])
    with catch_logging() as log:
        _fetch_file(url, archive_name, timeout=30., verbose=True)
    log = log.getvalue()
    assert ', resuming at %s' % sizeof_fmt(stop) in log
    with pytest.raises(Exception, match='Cannot use'):
        _fetch_file('NOT_AN_ADDRESS', op.join(tempdir, 'test'), verbose=False)
    resume_name = op.join(tempdir, "download_resume")
    # touch file
    with open(resume_name + '.part', 'w'):
        os.utime(resume_name + '.part', None)
    _fetch_file(url, resume_name, resume=True, timeout=30.,
                verbose=False)
    with pytest.raises(ValueError, match='Bad hash value'):
        _fetch_file(url, archive_name, hash_='a', verbose=False)
    with pytest.raises(RuntimeError, match='Hash mismatch'):
        _fetch_file(url, archive_name, hash_='a' * 32, verbose=False)


def test_url_to_local_path_traversal(tmpdir):
    """Test that _url_to_local_path blocks directory traversal."""
    base = str(tmpdir)
    ok = _url_to_local_path('https://example.com/a/b/file.txt', base)
    assert ok == op.join(base, 'a', 'b', 'file.txt')
    for bad_url in (
        'https://example.com/../secret.txt',
        'https://example.com/a/../../secret.txt',
        'https://example.com/%2e%2e/secret.txt',
        'https://example.com/',
    ):
        with pytest.raises(ValueError, match='Invalid URL'):
            _url_to_local_path(bad_url, base)


def test_safe_redirect_handler():
    """Test that redirects to non-HTTP(S) schemes are rejected."""
    handler = _SafeHTTPRedirectHandler()
    req = request.Request('https://example.com/start')
    for bad_target in ('file:///etc/passwd', 'ftp://example.com/file',
                       'javascript:alert(1)'):
        with pytest.raises(URLError, match='disallowed scheme'):
            handler.redirect_request(req, None, 302, 'Found', {}, bad_target)
    redirected = handler.redirect_request(
        req, None, 302, 'Found', {}, 'https://example.com/end')
    assert redirected.full_url == 'https://example.com/end'


def test_http_opener_respects_runtime_proxy(monkeypatch):
    """Test that proxy env vars set after import are honored."""
    monkeypatch.setenv('HTTPS_PROXY', 'http://proxy.example.com:8080')
    opener = _build_http_opener()
    proxy_handlers = [h for h in opener.handlers
                      if isinstance(h, request.ProxyHandler)]
    assert proxy_handlers
    assert proxy_handlers[0].proxies.get('https') == (
        'http://proxy.example.com:8080')


def test_fetch_file_hash_cleanup_and_sha256(tmpdir):
    """Test local HTTP fetch cleans .part on mismatch and verifies sha256."""
    payload = b'mne-security-test-payload'
    sha256_hex = hashlib.sha256(payload).hexdigest()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(('127.0.0.1', 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = 'http://127.0.0.1:%d/data.bin' % port
        dest = op.join(str(tmpdir), 'data.bin')

        # Hash mismatch must remove .part file
        with pytest.raises(RuntimeError, match='Hash mismatch'):
            _fetch_file(url, dest, hash_='0' * 64, hash_type='sha256',
                        verbose=False)
        assert not op.exists(dest)
        assert not op.exists(dest + '.part')

        # Valid sha256 succeeds
        _fetch_file(url, dest, hash_=sha256_hex, hash_type='sha256',
                    verbose=False)
        with open(dest, 'rb') as fid:
            assert fid.read() == payload
        assert hashfunc(dest, hash_type='sha256') == sha256_hex
        assert hashfunc(dest, hash_type='sha512') == (
            hashlib.sha512(payload).hexdigest())
        with pytest.raises(ValueError, match='Unsupported hash_type'):
            hashfunc(dest, hash_type='crc32')
    finally:
        server.shutdown()
        server.server_close()
