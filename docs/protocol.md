# Host ⇄ MCU wire protocol

A framed request/response protocol over a raw 8N1 UART (default 921600 baud).
The encoder/decoder is implemented twice, byte-for-byte:
`host/src/protocol.cpp` and `arm/src/protocol.c`. `tests/test_protocol.cpp`
is the contract test for both.

## Framing

```
+-------------------- COBS-encoded ---------------------+
| payload bytes ... | crc16_lo | crc16_hi |  ->  COBS   |  0x00
+-------------------------------------------------------+
```

1. CRC-16/CCITT-FALSE (poly `0x1021`, init `0xFFFF`) is computed over the raw
   payload and appended little-endian.
2. The `payload+crc` body is **COBS-encoded** so it contains no `0x00` byte.
3. A single `0x00` delimiter terminates the frame on the wire.

COBS (Consistent Overhead Byte Stuffing) guarantees the body is zero-free for
≤254-byte runs by replacing zeros with a pointer to the next zero, adding ~1
byte per 254. This lets the receiver resynchronize on any `0x00` without
escaping.

## Payloads

Little-endian packed structs (`#pragma pack(1)`), identical on both ends since
the MCU is little-endian.

**Request** (`kb_req_header_t`): magic `0xA7`, version `0x02`, `cmd`
(`RUN_ATTN=0x0001`, `PING=0x0002`), `seq`, `dim`, `causal`, and
`payload_floats = 3·seq·dim`, followed by Q, K, V as fp32 (single head).

**Response** (`kb_resp_header_t`): magic/version, `status` (0=ok), the DWT
`cycles` of the compute region, `out_floats = seq·dim`, `temp_milli_c`,
`vdda_milli_v`, followed by O as fp32.

## Timing semantics

The DWT cycle window on the MCU brackets **only** `q15_attention()`, never the
UART transfer, so `cycles / core_hz` is the compute latency. The host converts
with `--mcu-clock` (default 168 MHz). This is deliberate: the link is slow by
design and we don't want it polluting the compute measurement that the
co-design model consumes.
