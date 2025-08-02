/* Wire protocol — byte-for-byte mirror of host/include/kbench/protocol.hpp.
 * Cortex-M is little-endian, matching the host, so structs are memcpy-safe. */
#ifndef KBENCH_PROTOCOL_H
#define KBENCH_PROTOCOL_H

#include <stdint.h>
#include <stddef.h>

#define KB_PROTO_MAGIC    0xA7u
#define KB_PROTO_VERSION  0x02u
#define KB_CMD_RUN_ATTN   0x0001u
#define KB_CMD_PING       0x0002u

#define KB_STATUS_OK         0x0000u
#define KB_STATUS_BAD_MAGIC  0x0001u
#define KB_STATUS_TOO_BIG    0x0002u
#define KB_STATUS_BAD_CRC    0x0003u
#define KB_STATUS_BAD_CMD    0x0004u

typedef struct __attribute__((packed)) {
    uint8_t  magic;
    uint8_t  version;
    uint16_t cmd;
    uint16_t seq;
    uint16_t dim;
    uint8_t  causal;
    uint8_t  pad;
    uint32_t payload_floats;   /* 3*seq*dim */
} kb_req_header_t;

typedef struct __attribute__((packed)) {
    uint8_t  magic;
    uint8_t  version;
    uint16_t status;
    uint32_t cycles;
    uint32_t out_floats;       /* seq*dim */
    int16_t  temp_milli_c;
    uint16_t vdda_milli_v;
} kb_resp_header_t;

uint16_t kb_crc16_ccitt(const uint8_t *data, size_t n);

/* COBS, identical algorithm to the host. Return bytes written, or 0 on
 * overflow of the caller-provided output buffer. */
size_t kb_cobs_encode(const uint8_t *src, size_t n, uint8_t *out, size_t out_cap);
size_t kb_cobs_decode(const uint8_t *src, size_t n, uint8_t *out, size_t out_cap);

#endif /* KBENCH_PROTOCOL_H */
