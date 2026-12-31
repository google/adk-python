# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
import socket
from unittest import mock

from google.adk.tools import load_web_page as load_web_page_module
import google.adk.tools._url_validator as url_validator_module
import pytest
import requests

load_web_page = load_web_page_module.load_web_page


def _create_response(
    html: str,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> requests.Response:
  """Builds a response whose buffered body can be replayed by iter_content."""
  response = requests.Response()
  response.status_code = status_code
  response._content = html.encode('utf-8')  # pylint: disable=protected-access
  # load_web_page streams the body, so mark the buffered payload as already
  # read to make iter_content() replay it instead of touching response.raw.
  response._content_consumed = True  # pylint: disable=protected-access
  response.url = 'https://example.com'
  if headers:
    response.headers.update(headers)
  return response


def _clear_proxy_env(monkeypatch):
  for env_var in list(os.environ):
    if env_var.lower().endswith('_proxy'):
      monkeypatch.delenv(env_var, raising=False)


def _set_proxy_env(monkeypatch):
  monkeypatch.setenv('HTTP_PROXY', 'http://proxy.example.test:8080')
  monkeypatch.setenv('HTTPS_PROXY', 'http://proxy.example.test:8080')
  monkeypatch.setenv('NO_PROXY', '')


def _mock_getaddrinfo(monkeypatch, *addresses: str):
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(
          return_value=[
              (
                  socket.AF_INET6 if ':' in address else socket.AF_INET,
                  socket.SOCK_STREAM,
                  socket.IPPROTO_TCP,
                  '',
                  (address, 0),
              )
              for address in addresses
          ]
      ),
  )


def _mock_soup(monkeypatch, text: str = 'This page has enough words to keep.'):
  monkeypatch.setattr(
      'bs4.BeautifulSoup',
      mock.Mock(return_value=mock.Mock(get_text=mock.Mock(return_value=text))),
  )


def test_load_web_page_blocks_file_scheme_urls(monkeypatch):
  _clear_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page('file:///etc/passwd')

  assert result == 'Failed to fetch url: file:///etc/passwd'
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_loopback_ip_urls(monkeypatch):
  _clear_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page(
      'http://127.0.0.1:19876/latest/meta-data/iam/security-credentials/'
  )

  assert (
      result
      == 'Failed to fetch url:'
      ' http://127.0.0.1:19876/latest/meta-data/iam/security-credentials/'
  )
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_shared_address_space_urls(monkeypatch):
  _clear_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page('http://100.64.0.1/internal')

  assert result == 'Failed to fetch url: http://100.64.0.1/internal'
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_nat64_embedded_metadata_ip(monkeypatch):
  _clear_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page(
      'http://[64:ff9b::169.254.169.254]/computeMetadata/v1/'
  )

  assert (
      result
      == 'Failed to fetch url:'
      ' http://[64:ff9b::169.254.169.254]/computeMetadata/v1/'
  )
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_ipv4_compatible_embedded_private_ip(monkeypatch):
  _clear_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page('http://[::169.254.169.254]/latest/meta-data/')

  assert (
      result
      == 'Failed to fetch url: http://[::169.254.169.254]/latest/meta-data/'
  )
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_allows_public_nat64_ip(monkeypatch):
  _clear_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)

  captured_request: dict[str, object] = {}

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, stream, timeout, verify, cert, proxies
    captured_request['url'] = request.url
    captured_request['host_header'] = request.headers['Host']
    return _create_response(
        '<html><body><p>This page has enough words to keep.</p></body></html>'
    )

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)
  monkeypatch.setattr(
      'bs4.BeautifulSoup',
      mock.Mock(
          return_value=mock.Mock(
              get_text=mock.Mock(
                  return_value='This page has enough words to keep.'
              )
          )
      ),
  )

  result = load_web_page('http://[64:ff9b::8.8.8.8]/')

  assert result == 'This page has enough words to keep.'
  assert captured_request['url'] == 'http://[64:ff9b::808:808]/'
  assert captured_request['host_header'] == '[64:ff9b::8.8.8.8]'
  mock_get.assert_not_called()


def test_load_web_page_blocks_private_hostname_targets(monkeypatch):
  _clear_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(
          return_value=[(
              socket.AF_INET,
              socket.SOCK_STREAM,
              socket.IPPROTO_TCP,
              '',
              ('169.254.169.254', 0),
          )]
      ),
  )
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page('http://metadata.google.internal/computeMetadata/v1/')

  assert (
      result
      == 'Failed to fetch url:'
      ' http://metadata.google.internal/computeMetadata/v1/'
  )
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_uses_proxy_for_unresolved_public_hostnames(monkeypatch):
  _set_proxy_env(monkeypatch)
  # Split-horizon DNS and egress-only networks leave the proxy as the only
  # resolver, so a local lookup failure must not block the request.
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(side_effect=socket.gaierror('no such host')),
  )
  _mock_soup(monkeypatch)
  mock_get = mock.Mock(
      return_value=_create_response(
          '<html><body><p>This page has enough words to keep.</p></body></html>'
      )
  )
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  result = load_web_page('https://does-not-resolve.invalid')

  assert result == 'This page has enough words to keep.'
  mock_get.assert_called_once_with(
      'https://does-not-resolve.invalid',
      allow_redirects=False,
      timeout=load_web_page_module._DEFAULT_TIMEOUT_SECONDS,
      stream=True,
  )
  mock_send.assert_not_called()


def test_load_web_page_blocks_private_hostname_targets_behind_a_proxy(
    monkeypatch,
):
  """A proxy must not be a bypass for the resolved-address SSRF check."""
  _set_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '169.254.169.254')
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  url = 'http://metadata-alias.example.com/token'

  assert load_web_page(url) == f'Failed to fetch url: {url}'
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_nat64_embedded_metadata_ip_behind_a_proxy(
    monkeypatch,
):
  """The embedded-IPv4 check also covers hostnames screened for the proxy."""
  _set_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '64:ff9b::169.254.169.254')
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  url = 'http://nat64-alias.example.com/token'

  assert load_web_page(url) == f'Failed to fetch url: {url}'
  mock_get.assert_not_called()
  mock_send.assert_not_called()


@pytest.mark.parametrize(
    'url',
    [
        'http://metadata.google.internal/computeMetadata/v1/',
        'http://metadata/computeMetadata/v1/',
        'http://metadata.goog/computeMetadata/v1/',
        'http://intranet.corp.internal/secrets',
        'http://printer.local/status',
        'http://localhost:8080/admin',
    ],
)
def test_load_web_page_blocks_internal_hostnames_behind_a_proxy(
    monkeypatch, url
):
  """Internal names are rejected lexically, without relying on local DNS."""
  _set_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(side_effect=AssertionError('unexpected local DNS lookup')),
  )
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  assert load_web_page(url) == f'Failed to fetch url: {url}'
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_loopback_ip_urls_behind_a_proxy(monkeypatch):
  _set_proxy_env(monkeypatch)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)
  mock_send = mock.Mock()
  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', mock_send)

  url = 'http://169.254.169.254/computeMetadata/v1/'

  assert load_web_page(url) == f'Failed to fetch url: {url}'
  mock_get.assert_not_called()
  mock_send.assert_not_called()


def test_load_web_page_blocks_a_backslash_authority_behind_a_proxy(
    monkeypatch,
):
  """urllib3 would ask the proxy for 169.254.169.254, not example.com."""
  _set_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  mock_get = mock.Mock(
      return_value=_create_response(
          '<html><body><p>This page has enough words to keep.</p></body></html>'
      )
  )
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)

  url = 'http://169.254.169.254\\@example.com/latest/meta-data/'

  assert load_web_page(url) == f'Failed to fetch url: {url}'
  mock_get.assert_not_called()


def test_load_web_page_fetches_public_urls_by_pinning_the_resolved_ip(
    monkeypatch,
):
  _clear_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(
          return_value=[(
              socket.AF_INET,
              socket.SOCK_STREAM,
              socket.IPPROTO_TCP,
              '',
              ('93.184.216.34', 0),
          )]
      ),
  )
  mock_soup = mock.Mock()
  mock_soup.get_text.return_value = 'This page has enough words to keep.\ntiny'
  monkeypatch.setattr('bs4.BeautifulSoup', mock.Mock(return_value=mock_soup))
  captured_request: dict[str, object] = {}

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, stream, timeout, verify, cert
    captured_request['url'] = request.url
    captured_request['host_header'] = request.headers['Host']
    captured_request['proxies'] = proxies
    return _create_response(
        '<html><body><p>This page has enough words to keep.</p>'
        '<p>tiny</p></body></html>'
    )

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)

  result = load_web_page('https://example.com/search?q=adk')

  assert result == 'This page has enough words to keep.'
  assert captured_request['url'] == 'https://93.184.216.34/search?q=adk'
  assert captured_request['host_header'] == 'example.com'
  assert not captured_request['proxies']
  mock_get.assert_not_called()


def test_load_web_page_tries_another_resolved_address_after_connect_error(
    monkeypatch,
):
  _clear_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(
          return_value=[
              (
                  socket.AF_INET,
                  socket.SOCK_STREAM,
                  socket.IPPROTO_TCP,
                  '',
                  ('93.184.216.34', 0),
              ),
              (
                  socket.AF_INET,
                  socket.SOCK_STREAM,
                  socket.IPPROTO_TCP,
                  '',
                  ('93.184.216.35', 0),
              ),
          ]
      ),
  )
  monkeypatch.setattr(
      'bs4.BeautifulSoup',
      mock.Mock(
          return_value=mock.Mock(
              get_text=mock.Mock(
                  return_value='This page has enough words to keep.'
              )
          )
      ),
  )
  captured_urls: list[str] = []

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, stream, timeout, verify, cert, proxies
    captured_urls.append(request.url)
    if len(captured_urls) == 1:
      raise requests.ConnectionError('first address failed')
    return _create_response(
        '<html><body><p>This page has enough words to keep.</p></body></html>'
    )

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)
  mock_get = mock.Mock()
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)

  result = load_web_page('https://example.com')

  assert result == 'This page has enough words to keep.'
  assert captured_urls == [
      'https://93.184.216.34',
      'https://93.184.216.35',
  ]
  mock_get.assert_not_called()


def test_load_web_page_shares_one_deadline_across_resolved_addresses(
    monkeypatch,
):
  """A host answering with many dead addresses cannot restart the timeout."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(
      monkeypatch, *(f'93.184.216.{last_octet}' for last_octet in range(1, 21))
  )
  timeout_seconds = load_web_page_module._DEFAULT_TIMEOUT_SECONDS
  monkeypatch.setattr(
      load_web_page_module, '_MAX_FETCH_SECONDS', 2 * timeout_seconds + 10
  )
  clock = {'now': 0.0}
  monkeypatch.setattr(
      load_web_page_module,
      'time',
      mock.Mock(monotonic=lambda: clock['now']),
  )
  captured_timeouts: list[float] = []

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, verify, cert, proxies
    captured_timeouts.append(timeout)
    # Every address is blackholed, so each attempt burns its whole timeout.
    clock['now'] += timeout
    raise requests.ConnectionError('no route to host')

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )
  assert captured_timeouts == [timeout_seconds, timeout_seconds, 10]


def test_load_web_page_passes_timeout_to_pinned_session(monkeypatch):
  """Verify that the default timeout is passed to the pinned IP session."""
  _clear_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(
          return_value=[(
              socket.AF_INET,
              socket.SOCK_STREAM,
              socket.IPPROTO_TCP,
              '',
              ('93.184.216.34', 0),
          )]
      ),
  )
  monkeypatch.setattr(
      'bs4.BeautifulSoup',
      mock.Mock(
          return_value=mock.Mock(
              get_text=mock.Mock(
                  return_value='This page has enough words to keep.'
              )
          )
      ),
  )
  captured_timeouts: list[object] = []

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, verify, cert, proxies
    captured_timeouts.append(timeout)
    return _create_response(
        '<html><body><p>This page has enough words to keep.</p></body></html>'
    )

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  load_web_page('https://example.com')

  assert captured_timeouts == [load_web_page_module._DEFAULT_TIMEOUT_SECONDS]


def test_load_web_page_passes_timeout_to_proxied_get(monkeypatch):
  """Verify that the default timeout is passed to requests.get when proxy is used."""
  _set_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(side_effect=socket.gaierror('no such host')),
  )
  _mock_soup(monkeypatch)
  mock_get = mock.Mock(
      return_value=_create_response(
          '<html><body><p>This page has enough words to keep.</p></body></html>'
      )
  )
  monkeypatch.setattr(load_web_page_module.requests, 'get', mock_get)

  load_web_page('https://does-not-resolve.invalid')

  mock_get.assert_called_once_with(
      'https://does-not-resolve.invalid',
      allow_redirects=False,
      timeout=load_web_page_module._DEFAULT_TIMEOUT_SECONDS,
      stream=True,
  )


def test_load_web_page_returns_failure_on_timeout(monkeypatch):
  """Verify that a timeout exception is converted to a failed to fetch message."""
  _clear_proxy_env(monkeypatch)
  monkeypatch.setattr(
      url_validator_module.socket,
      'getaddrinfo',
      mock.Mock(
          return_value=[(
              socket.AF_INET,
              socket.SOCK_STREAM,
              socket.IPPROTO_TCP,
              '',
              ('93.184.216.34', 0),
          )]
      ),
  )

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    raise requests.exceptions.Timeout('boom')

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  result = load_web_page('https://example.com')

  assert result == 'Failed to fetch url: https://example.com'


def test_load_web_page_streams_the_body_of_pinned_requests(monkeypatch):
  """The body must be streamed so the size cap applies before buffering."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  captured_streams: list[object] = []

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, timeout, verify, cert, proxies
    captured_streams.append(stream)
    return _create_response(
        '<html><body><p>This page has enough words to keep.</p></body></html>'
    )

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  load_web_page('https://example.com')

  assert captured_streams == [True]


def test_load_web_page_rejects_bodies_larger_than_the_cap(monkeypatch):
  """An oversized body is dropped instead of being buffered in memory."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  monkeypatch.setattr(load_web_page_module, '_MAX_RESPONSE_BYTES', 64)
  monkeypatch.setattr(load_web_page_module, '_RESPONSE_CHUNK_BYTES', 8)

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    return _create_response('a' * 1024)

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )


def test_load_web_page_rejects_an_oversized_declared_content_length(
    monkeypatch,
):
  """A large Content-Length is rejected without reading the body at all."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  response = _create_response(
      'a' * 16,
      headers={
          'Content-Length': str(
              load_web_page_module._MAX_RESPONSE_BYTES + 1  # pylint: disable=protected-access
          )
      },
  )
  response.iter_content = mock.Mock(
      side_effect=AssertionError('body must not be read')
  )

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    return response

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )


@pytest.mark.parametrize('declared_length', ['-1', 'not-a-number'])
def test_load_web_page_still_caps_an_unusable_content_length(
    monkeypatch, declared_length
):
  """A negative or malformed Content-Length falls back to the stream cap."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  monkeypatch.setattr(load_web_page_module, '_MAX_RESPONSE_BYTES', 64)
  monkeypatch.setattr(load_web_page_module, '_RESPONSE_CHUNK_BYTES', 8)

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    return _create_response(
        'a' * 1024, headers={'Content-Length': declared_length}
    )

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )


def test_load_web_page_rejects_bodies_that_exceed_the_fetch_deadline(
    monkeypatch,
):
  """A drip-feed body is abandoned once the fetch budget is spent."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  clock = {'now': 0.0}
  monkeypatch.setattr(
      load_web_page_module,
      'time',
      mock.Mock(monotonic=lambda: clock['now']),
  )
  response = _create_response('a' * 1024)

  def _slow_chunks(chunk_size=1, decode_unicode=False):
    del chunk_size, decode_unicode
    clock['now'] = load_web_page_module._MAX_FETCH_SECONDS + 1
    yield b'a' * 1024

  response.iter_content = mock.Mock(side_effect=_slow_chunks)

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    return response

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )
  response.iter_content.assert_called_once()


def test_load_web_page_skips_body_read_when_fetch_deadline_already_passed(
    monkeypatch,
):
  """A response arriving past the fetch deadline is rejected without reading."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  clock = {'now': 0.0}
  monkeypatch.setattr(
      load_web_page_module,
      'time',
      mock.Mock(monotonic=lambda: clock['now']),
  )
  response = _create_response('')
  response.iter_content = mock.Mock(
      side_effect=AssertionError('body must not be read')
  )

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    clock['now'] = load_web_page_module._MAX_FETCH_SECONDS + 1
    return response

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )


def test_load_web_page_rejects_a_proxied_body_past_the_fetch_deadline(
    monkeypatch,
):
  """The proxied path spends one fetch budget across headers and body."""
  _set_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)
  clock = {'now': 0.0}
  monkeypatch.setattr(
      load_web_page_module,
      'time',
      mock.Mock(monotonic=lambda: clock['now']),
  )
  response = _create_response('a' * 1024)

  def _slow_chunks(chunk_size=1, decode_unicode=False):
    del chunk_size, decode_unicode
    clock['now'] += 11
    yield b'a' * 1024

  response.iter_content = mock.Mock(side_effect=_slow_chunks)

  def _get(url, **kwargs):
    del url, kwargs
    clock['now'] += load_web_page_module._MAX_FETCH_SECONDS - 10
    return response

  monkeypatch.setattr(load_web_page_module.requests, 'get', _get)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )
  response.iter_content.assert_called_once()


def test_load_web_page_returns_failure_for_non_200_responses(monkeypatch):
  """A non-200 status is reported as a fetch failure, as it was before."""
  _clear_proxy_env(monkeypatch)
  _mock_getaddrinfo(monkeypatch, '93.184.216.34')
  _mock_soup(monkeypatch)

  def _send(
      self,
      request,
      stream=False,
      timeout=None,
      verify=True,
      cert=None,
      proxies=None,
  ):
    del self, request, stream, timeout, verify, cert, proxies
    return _create_response('<html><body>nope</body></html>', status_code=404)

  monkeypatch.setattr(load_web_page_module.HTTPAdapter, 'send', _send)

  assert load_web_page('https://example.com') == (
      'Failed to fetch url: https://example.com'
  )


@pytest.mark.parametrize(
    ('html', 'expected'),
    [
        (
            (
                '<html><body><nav>首页</nav>'
                '<p>2024款Model Y补贴后起售价为24.99万元。</p></body></html>'
            ),
            '2024款Model Y补贴后起售价为24.99万元。',
        ),
        (
            (
                '<html><body><nav>ホーム</nav>'
                '<p>今月の注文分は4週間後に納車が始まります。</p></body></html>'
            ),
            '今月の注文分は4週間後に納車が始まります。',
        ),
    ],
    ids=['chinese', 'japanese'],
)
def test_load_web_page_keeps_lines_of_scripts_written_without_spaces(
    monkeypatch, html, expected
):
  monkeypatch.setattr(
      load_web_page_module,
      '_fetch_content',
      mock.Mock(return_value=html.encode()),
  )

  assert load_web_page('https://example.com/') == expected


@pytest.mark.parametrize(
    ('line', 'expected'),
    [
        ('This page has enough words to keep.', 7),
        ('- Home -', 3),
        ('首页', 2),
        ('本月下单的车辆预计四周后开始交付。', 16),
        ('2024款Model Y价格', 6),
        ('ホーム', 3),
        ('ﾎｰﾑ', 3),
        ('𠮷𠮟', 2),
        ('สวัสดีครับ', 7),
    ],
)
def test_count_words_counts_each_letter_of_an_unspaced_script(line, expected):
  assert load_web_page_module._count_words(line) == expected


def test_load_web_page_preserves_legacy_url_validator_aliases():
  """Verifies legacy private aliases point to the renamed helpers."""
  # pylint: disable=protected-access
  assert (
      load_web_page_module._is_blocked_address
      is url_validator_module.is_blocked_address
  )
  assert (
      load_web_page_module._is_blocked_hostname
      is url_validator_module.is_blocked_hostname
  )
  assert (
      load_web_page_module._parse_ip_literal
      is url_validator_module.parse_ip_literal
  )
  assert (
      load_web_page_module._parse_request_target
      is url_validator_module.parse_request_target
  )
