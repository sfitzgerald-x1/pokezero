"""Minimal Kubernetes API client for the job manager (standard library only).

The client only issues the requests the manager's Role allows: create a Job,
get or delete a Job by name, and get or update one Lease. It never lists or
watches anything. The bearer token is re-read from disk for every request so a
rotated projected token is picked up, and it is never logged.
"""
from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from pathlib import Path

SERVICE_ACCOUNT_DIR = Path('/var/run/secrets/kubernetes.io/serviceaccount')
MAX_RESPONSE_BYTES = 1024 * 1024
# The server did not apply a request answered with one of these (429: refused before processing).
DEFINITE_REJECTIONS = (400, 401, 403, 404, 405, 409, 410, 413, 415, 422, 429)


class ApiError(Exception):
    """A non-success API response. Carries the status code and the API reason."""

    def __init__(self, status: int, reason: str, message: str = ''):
        super().__init__(f'{status} {reason}'[:200])
        self.status = status
        self.reason = str(reason)[:100]
        self.message = str(message)[:300]

    @property
    def definite(self) -> bool:
        """True when the server definitely did not apply the request."""
        return self.status in DEFINITE_REJECTIONS


class KubeClient:
    def __init__(self, base_url: str, namespace: str, *, token_path: Path | None = None,
                 ca_path: Path | None = None, timeout: float = 10.0):
        self.base_url = base_url.rstrip('/')
        self.namespace = namespace
        self.token_path = token_path
        self.timeout = timeout
        self._context = None
        if self.base_url.startswith('https://'):
            self._context = ssl.create_default_context(cafile=str(ca_path) if ca_path else None)

    @classmethod
    def in_cluster(cls, namespace: str | None = None) -> 'KubeClient':
        import os
        host = os.environ['KUBERNETES_SERVICE_HOST']
        port = os.environ.get('KUBERNETES_SERVICE_PORT', '443')
        if ':' in host and not host.startswith('['):
            host = f'[{host}]'
        ns = namespace or (SERVICE_ACCOUNT_DIR / 'namespace').read_text().strip()
        return cls(f'https://{host}:{port}', ns, token_path=SERVICE_ACCOUNT_DIR / 'token',
                   ca_path=SERVICE_ACCOUNT_DIR / 'ca.crt')

    def _request(self, method: str, path: str, body=None):
        headers = {'Accept': 'application/json'}
        if self.token_path is not None:
            headers['Authorization'] = 'Bearer ' + self.token_path.read_text().strip()
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            headers['Content-Type'] = 'application/json'
        request = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=self._context) as response:
                payload = response.read(MAX_RESPONSE_BYTES + 1)
                if len(payload) > MAX_RESPONSE_BYTES:
                    raise ApiError(response.status, 'ResponseTooLarge')
                try:
                    return json.loads(payload) if payload else {}
                except ValueError:
                    raise ApiError(response.status, 'InvalidResponse') from None
        except urllib.error.HTTPError as error:
            reason, message = error.reason or '', ''
            try:
                status = json.loads(error.read(MAX_RESPONSE_BYTES) or b'{}')
                if not isinstance(status, dict):
                    status = {}
                reason = status.get('reason') or reason
                message = status.get('message') or ''
            except ValueError:
                pass
            raise ApiError(error.code, str(reason), str(message)) from None

    def _jobs(self, name: str = '') -> str:
        return f'/apis/batch/v1/namespaces/{self.namespace}/jobs' + (f'/{name}' if name else '')

    def get_job(self, name: str) -> dict | None:
        try:
            return self._request('GET', self._jobs(name))
        except ApiError as error:
            if error.status == 404:
                return None
            raise

    def create_job(self, data: bytes) -> dict:
        """POST exactly these bytes. Raises ApiError or a transport error (OSError)."""
        return self._request('POST', self._jobs() + '?fieldValidation=Strict', data)

    def delete_job(self, name: str, uid: str) -> bool:
        """Delete exactly the Job with this UID. False if it is already gone.

        The UID precondition makes the API server refuse (409) if the name now
        belongs to a different object. Foreground propagation keeps the Job visible,
        with a deletionTimestamp, until its pods are gone.
        """
        options = {'kind': 'DeleteOptions', 'apiVersion': 'v1', 'propagationPolicy': 'Foreground',
                   'preconditions': {'uid': uid}}
        try:
            self._request('DELETE', self._jobs(name), options)
            return True
        except ApiError as error:
            if error.status == 404:
                return False
            raise

    def _lease(self, name: str) -> str:
        return f'/apis/coordination.k8s.io/v1/namespaces/{self.namespace}/leases/{name}'

    def get_lease(self, name: str) -> dict:
        return self._request('GET', self._lease(name))

    def update_lease(self, lease: dict) -> dict:
        return self._request('PUT', self._lease(lease['metadata']['name']), lease)
