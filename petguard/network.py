"""System DNS for MAP, owned by the single identification worker."""
from concurrent.futures import Future, TimeoutError as LookupTimeout
import socket
import threading
import time

from .diagnostics import LOG


def _lookup(result, address):
    # Never pass a frame, connection or credentials to the resolver thread.
    try:
        entries = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)
        if not entries:
            raise socket.gaierror(socket.EAI_NONAME, 'No addresses')
        result.set_result((entries, time.monotonic()))
    except Exception as error:
        result.set_exception(error)


class MapResolver:
    """One pending lookup, even if libc outlives the caller's wait budget."""
    def __init__(self):
        self.pending = None
        self.cached = None

    def resolve(self, address, timeout):
        if self.cached:
            key, entries, expires = self.cached
            if key == address and time.monotonic() < expires:
                return entries
            self.cached = None

        # MAP has a single fixed endpoint. A late lookup may help a later
        # frame, but the expired request itself can never resume or upload.
        if self.pending is None:
            future = Future()
            threading.Thread(target=_lookup, args=(future, address), daemon=True,
                             name='petguard-dns').start()
            self.pending = (address, future)
        key, future = self.pending
        try:
            entries, finished = future.result(timeout=timeout)
        except LookupTimeout:
            raise socket.gaierror(socket.EAI_AGAIN, 'DNS wait expired') from None
        finally:
            if future.done():
                self.pending = None
        if key != address or time.monotonic() >= finished + 60:
            raise socket.gaierror(socket.EAI_AGAIN, 'Expired lookup')
        self.cached = (key, entries, finished + 60)
        return entries

    def connect(self, address, timeout, source_address=None):
        """Replace only TCP dialing; HTTPSConnection still handles SNI and TLS."""
        start = time.monotonic()
        entries = self.resolve(address, min(2, timeout))
        LOG.info('MAP DNS elapsed=%.3fs', time.monotonic() - start)
        for index, (family, kind, proto, _, endpoint) in enumerate(entries):
            left = start + timeout - time.monotonic()
            if left <= 0:
                raise TimeoutError()
            sock = None
            try:
                sock = socket.socket(family, kind, proto)
                sock.settimeout(left)
                if source_address:
                    sock.bind(source_address)
                sock.connect(endpoint)
                return sock
            except OSError:
                if sock is not None:
                    sock.close()
                if index == len(entries) - 1:
                    raise


MAP_RESOLVER = MapResolver()