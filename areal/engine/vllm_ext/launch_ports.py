# SPDX-License-Identifier: Apache-2.0
"""Coordinate vLLM rendezvous selection across local workers and jobs."""

import errno
import socket
from contextlib import contextmanager

from areal.utils.network import find_free_ports, is_port_free


@contextmanager
def rendezvous_lease(http_port):
    """Hold the abstract socket through exec. Nonparticipants can still race."""
    excluded = {http_port}
    for _ in range(64):
        port = find_free_ports(1, exclude_ports=excluded)[0]
        excluded.add(port)
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as lease:
            try:
                lease.bind(f"\0areal-vllm-rendezvous-{port}")
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                continue
            if not is_port_free(port):
                continue
            yield port, lease.fileno()
            return
    raise RuntimeError("No free coordinated vLLM rendezvous port")
