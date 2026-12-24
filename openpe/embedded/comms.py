"""Communication links between controllers (CAN, UART, SPI, Ethernet-class fieldbus) as control blocks.

A link transmits the input signal once per ``period``; each message occupies the bus for ``frame_bits / bitrate`` seconds, arrives after that plus a
fixed ``latency`` (stack and driver time) and any queueing behind other traffic (``bus_load`` adds the expected wait of a utilised bus), and is lost with
probability ``loss``.  The receiver holds the last good value.  ``can_frame_bits`` gives the worst-case frame length of a CAN message including
stuffing (the standard formula).

    c.add(CommLink("rx", "tx", period=1e-3, bitrate=500e3, frame_bits=can_frame_bits(8), latency=50e-6, loss=0.001, seed=3))
"""
import numpy as np

from ..controls.blocks import Block


def can_frame_bits(data_bytes, extended=False):
    """Worst-case length of a CAN data frame in bits, bit stuffing included: 8 n + 47 + floor((34 + 8 n - 1) / 4) (standard 11-bit id)."""
    n = int(data_bytes)
    if not 0 <= n <= 8:
        raise ValueError("classic CAN carries 0-8 data bytes")
    if extended:
        return 8 * n + 67 + (54 + 8 * n - 1) // 4
    return 8 * n + 47 + (34 + 8 * n - 1) // 4


class CommLink(Block):
    def __init__(self, out, inp, period, bitrate=500e3, frame_bits=111, latency=0.0, loss=0.0, bus_load=0.0, seed=0, ic=0.0):
        super().__init__(out, inp)
        self.period, self.bitrate, self.frame_bits = float(period), float(bitrate), int(frame_bits)
        self.latency, self.loss, self.bus_load, self.seed, self.ic = float(latency), float(loss), float(bus_load), int(seed), float(ic)
        if not 0.0 <= self.loss < 1.0 or not 0.0 <= self.bus_load < 1.0:
            raise ValueError("loss and bus_load must be in [0, 1)")
        if self.frame_bits / self.bitrate > self.period:
            raise ValueError("the frame takes longer to send than the message period: the bus cannot carry this signal")

    @property
    def transit_time(self):
        t = self.frame_bits / self.bitrate
        return self.latency + t + (t * self.bus_load / (1.0 - self.bus_load) / 2.0 if self.bus_load else 0.0)

    def init(self, ctx):
        self.rng = np.random.default_rng(self.seed)
        self.next_tx, self.queue, self.y = 0.0, [], self.ic
        self.sent = self.lost = 0

    def step(self, u, ctx):
        t = ctx.t
        if t + 1e-12 >= self.next_tx:
            self.sent += 1
            if self.rng.random() >= self.loss:
                self.queue.append((t + self.transit_time, u[0]))
            else:
                self.lost += 1
            self.next_tx += self.period
            while self.next_tx <= t:
                self.next_tx += self.period
        while self.queue and self.queue[0][0] <= t + 1e-12:
            self.y = self.queue.pop(0)[1]
        return self.y
