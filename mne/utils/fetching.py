# -*- coding: utf-8 -*-
"""File downloading functions."""
# Authors: Alexandre Gramfort <alexandre.gramfort@inria.fr>
#
# License: BSD (3-clause)

from contextlib import closing
import os
import shutil
import time
from urllib import parse, request
from urllib.error import HTTPError, URLError

from .progressbar import ProgressBar
from .numerics import hashfunc
from .misc import sizeof_fmt
from ._logging import logger, verbose


# Adapted from nilearn

_MAX_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB cap to avoid unbounded memory
_HASH_LENGTHS = {
    'md5': 32,
    'sha1': 40,
    'sha256': 64,
    'sha512': 128,
}


class _SafeHTTPRedirectHandler(request.HTTPRedirectHandler):
    """HTTP redirect handler that only permits http and https schemes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        scheme = parse.urlparse(newurl).scheme.lower()
        if scheme not in ('http', 'https'):
            raise URLError(
                'Refusing to follow redirect to disallowed scheme %r'
                % (scheme,))
        return super().redirect_request(
            req, fp, code, msg, headers, newurl)


def _build_http_opener():
    """Build an HTTP opener honoring current environment proxy settings."""
    return request.build_opener(_SafeHTTPRedirectHandler)


def _get_http(url, temp_file_name, initial_size, timeout, verbose_bool):
    """Safely (resume a) download to a file from http(s)."""
    # Actually do the reading
    opener = _build_http_opener()
    response = None
    extra = ''
    if initial_size > 0:
        logger.debug('  Resuming at %s' % (initial_size,))
        req = request.Request(
            url, headers={'Range': 'bytes=%s-' % (initial_size,)})
        try:
            response = opener.open(req, timeout=timeout)
            content_range = response.info().get('Content-Range', None)
            if (content_range is None or not content_range.startswith(
                    'bytes %s-' % (initial_size,))):
                response.close()
                raise IOError('Server does not support resuming')
        except (KeyError, HTTPError, URLError, IOError):
            if response is not None:
                response.close()
            initial_size = 0
            response = None
        else:
            extra = ', resuming at %s' % (sizeof_fmt(initial_size),)
    if response is None:
        response = opener.open(request.Request(url), timeout=timeout)
    with closing(response):
        raw_len = response.headers.get('Content-Length', '0').strip()
        try:
            file_size = max(0, int(raw_len))
        except ValueError:
            file_size = 0
        file_size += initial_size
        url = response.geturl()
        if parse.urlparse(url).scheme.lower() not in ('http', 'https'):
            raise URLError(
                'Refusing response from disallowed scheme in %r' % (url,))
        logger.info('Downloading %s (%s%s)'
                    % (url, sizeof_fmt(file_size), extra))
        del url
        mode = 'ab' if initial_size > 0 else 'wb'
        progress = ProgressBar(file_size, initial_size, unit='B',
                               mesg='Downloading', unit_scale=True,
                               unit_divisor=1024)
        del file_size
        chunk_size = 8192  # 2 ** 13
        with open(temp_file_name, mode) as local_file:
            while True:
                t0 = time.time()
                chunk = response.read(chunk_size)
                dt = time.time() - t0
                if dt < 0.01:
                    chunk_size = min(chunk_size * 2, _MAX_CHUNK_SIZE)
                elif dt > 0.1 and chunk_size > 8192:
                    chunk_size = chunk_size // 2
                if not chunk:
                    break
                local_file.write(chunk)
                progress.update_with_increment_value(len(chunk))


@verbose
def _fetch_file(url, file_name, print_destination=True, resume=True,
                hash_=None, timeout=30., hash_type='md5', verbose=None):
    """Load requested file, downloading it if needed or requested.

    Parameters
    ----------
    url: string
        The url of file to be downloaded.
    file_name: string
        Name, along with the path, of where downloaded file will be saved.
    print_destination: bool, optional
        If true, destination of where file was saved will be printed after
        download finishes.
    resume: bool, optional
        If true, try to resume partially downloaded files.
    hash_ : str | None
        The hash of the file to check. If None, no checking is
        performed.
    timeout : float
        The URL open timeout.
    hash_type : str
        The type of hashing to use such as "md5" or "sha1"
    %(verbose)s
    """
    # Adapted from NISL:
    # https://github.com/nisl/tutorial/blob/master/nisl/datasets.py
    expected_len = _HASH_LENGTHS.get(hash_type)
    if hash_ is not None and expected_len is not None and (
            not isinstance(hash_, str) or len(hash_) != expected_len):
        raise ValueError('Bad hash value given, should be a %d-character '
                         'string:\n%s' % (expected_len, hash_))
    temp_file_name = file_name + ".part"
    verbose_bool = (logger.level <= 20)  # 20 is info
    scheme = parse.urlparse(url).scheme.lower()
    if scheme not in ('http', 'https'):
        raise NotImplementedError('Cannot use scheme %r' % (scheme,))
    try:
        # Triage resume
        if not os.path.exists(temp_file_name):
            resume = False
        if resume:
            with open(temp_file_name, 'rb', buffering=0) as local_file:
                local_file.seek(0, 2)
                initial_size = local_file.tell()
            del local_file
        else:
            initial_size = 0
        _get_http(url, temp_file_name, initial_size, timeout, verbose_bool)

        # check hash sum eg md5sum
        if hash_ is not None:
            logger.info('Verifying hash %s.' % (hash_,))
            hashsum = hashfunc(temp_file_name, hash_type=hash_type)
            if hash_ != hashsum:
                if os.path.exists(temp_file_name):
                    os.remove(temp_file_name)
                raise RuntimeError('Hash mismatch for downloaded file %s, '
                                   'expected %s but got %s'
                                   % (temp_file_name, hash_, hashsum))
        shutil.move(temp_file_name, file_name)
        if print_destination is True:
            logger.info('File saved as %s.\n' % file_name)
    except Exception:
        logger.error('Error while fetching file %s.'
                     ' Dataset fetching aborted.' % url)
        raise


def _url_to_local_path(url, path):
    """Mirror a url path in a local destination (keeping folder structure)."""
    destination = parse.urlparse(url).path
    # First char should be '/', and it needs to be discarded
    if len(destination) < 2 or destination[0] != '/':
        raise ValueError('Invalid URL')
    rel_path = request.url2pathname(destination)[1:]
    base_real = os.path.realpath(path)
    dest_real = os.path.realpath(os.path.join(base_real, rel_path))
    try:
        common = os.path.commonpath([base_real, dest_real])
    except ValueError:
        raise ValueError('Invalid URL')
    if common != base_real or dest_real == base_real:
        raise ValueError('Invalid URL')
    return os.path.join(path, rel_path)
