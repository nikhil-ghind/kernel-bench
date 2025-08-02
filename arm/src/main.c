/* kbench firmware main loop.
 *
 * Bare-metal request/response server over USART2:
 *   1. read a COBS frame (until 0x00), decode, verify CRC,
 *   2. dispatch on cmd: PING or RUN_ATTN,
 *   3. for RUN_ATTN: parse Q/K/V, run Q15 attention bracketed by the DWT cycle
 *      counter, sample temp/VDDA, frame the output + diagnostics back.
 *
 * The cycle window covers ONLY q15_attention(), so the reported figure is the
 * compute cost, independent of the (much slower) UART transfer. */
#include "attention_q15.h"
#include "board.h"
#include "diag.h"
#include "protocol.h"
#include "uart.h"

#include <math.h>
#include <string.h>

void clock_init(void);  /* in startup.c */

/* One static RX/TX frame buffer pair. RX must hold the COBS-encoded form of
 * (header + 3*seq*dim floats + crc); +64 covers COBS overhead and headroom. */
#define WIRE_CAP  (sizeof(kb_req_header_t) + KB_MAX_FLOATS * 4u + 64u)
static uint8_t  s_rx_cobs[WIRE_CAP];
static uint8_t  s_decoded[WIRE_CAP];
static uint8_t  s_tx_payload[sizeof(kb_resp_header_t) + KB_MAX_SEQ * KB_MAX_DIM * 4u + 4u];
static uint8_t  s_tx_cobs[WIRE_CAP];

static float s_q[KB_MAX_SEQ * KB_MAX_DIM];
static float s_k[KB_MAX_SEQ * KB_MAX_DIM];
static float s_v[KB_MAX_SEQ * KB_MAX_DIM];
static float s_o[KB_MAX_SEQ * KB_MAX_DIM];

/* Read one delimiter-terminated frame into s_rx_cobs; return its length. */
static size_t read_frame(void) {
    size_t n = 0;
    for (;;) {
        uint8_t b = uart_getc();
        if (b == 0x00) return n;
        if (n < sizeof(s_rx_cobs)) s_rx_cobs[n++] = b;
        /* else: overflow — keep draining until delimiter, frame will fail CRC */
    }
}

static void send_payload(const uint8_t *payload, size_t n) {
    uint16_t crc = kb_crc16_ccitt(payload, n);
    /* Append CRC to a temp view then COBS-encode the whole body. */
    static uint8_t body[sizeof(s_tx_payload) + 2];
    memcpy(body, payload, n);
    body[n]     = (uint8_t)(crc & 0xFF);
    body[n + 1] = (uint8_t)(crc >> 8);
    size_t enc = kb_cobs_encode(body, n + 2, s_tx_cobs, sizeof(s_tx_cobs));
    uart_write(s_tx_cobs, enc);
    uart_putc(0x00);
}

static void send_status(uint16_t status) {
    kb_resp_header_t r;
    memset(&r, 0, sizeof(r));
    r.magic = KB_PROTO_MAGIC;
    r.version = KB_PROTO_VERSION;
    r.status = status;
    memcpy(s_tx_payload, &r, sizeof(r));
    send_payload(s_tx_payload, sizeof(r));
}

static void handle_run(const kb_req_header_t *h, const uint8_t *body, size_t blen) {
    const uint16_t S = h->seq, D = h->dim;
    if ((uint32_t)S * D > KB_MAX_SEQ * KB_MAX_DIM ||
        h->payload_floats != 3u * (uint32_t)S * D) {
        send_status(KB_STATUS_TOO_BIG);
        return;
    }
    const size_t need = sizeof(kb_req_header_t) + (size_t)h->payload_floats * 4u;
    if (blen < need) { send_status(KB_STATUS_BAD_CMD); return; }

    const float *fp = (const float *)(body + sizeof(kb_req_header_t));
    memcpy(s_q, fp,                (size_t)S * D * 4u);
    memcpy(s_k, fp + (size_t)S * D, (size_t)S * D * 4u);
    memcpy(s_v, fp + 2u * S * D,    (size_t)S * D * 4u);

    const float scale = 1.0f / sqrtf((float)D);

    uint32_t t0 = dwt_now();
    int rc = q15_attention(s_q, s_k, s_v, s_o, S, D, scale, h->causal);
    uint32_t cycles = dwt_now() - t0;
    if (rc != 0) { send_status(KB_STATUS_TOO_BIG); return; }

    kb_resp_header_t r;
    memset(&r, 0, sizeof(r));
    r.magic = KB_PROTO_MAGIC;
    r.version = KB_PROTO_VERSION;
    r.status = KB_STATUS_OK;
    r.cycles = cycles;
    r.out_floats = (uint32_t)S * D;
    r.temp_milli_c = diag_temp_milli_c();
    r.vdda_milli_v = diag_vdda_milli_v();

    memcpy(s_tx_payload, &r, sizeof(r));
    memcpy(s_tx_payload + sizeof(r), s_o, (size_t)r.out_floats * 4u);
    send_payload(s_tx_payload, sizeof(r) + (size_t)r.out_floats * 4u);
}

int main(void) {
    clock_init();
    dwt_cycle_init();
    uart_init(UART_BAUD);
    diag_init();

    for (;;) {
        size_t raw = read_frame();
        size_t blen = kb_cobs_decode(s_rx_cobs, raw, s_decoded, sizeof(s_decoded));
        if (blen < sizeof(kb_req_header_t) + 2u) { send_status(KB_STATUS_BAD_CMD); continue; }

        /* trailing 2 bytes are CRC over the rest */
        uint16_t want = (uint16_t)s_decoded[blen - 2] | ((uint16_t)s_decoded[blen - 1] << 8);
        if (kb_crc16_ccitt(s_decoded, blen - 2) != want) { send_status(KB_STATUS_BAD_CRC); continue; }
        blen -= 2;

        kb_req_header_t h;
        memcpy(&h, s_decoded, sizeof(h));
        if (h.magic != KB_PROTO_MAGIC) { send_status(KB_STATUS_BAD_MAGIC); continue; }

        switch (h.cmd) {
            case KB_CMD_PING:     send_status(KB_STATUS_OK); break;
            case KB_CMD_RUN_ATTN: handle_run(&h, s_decoded, blen); break;
            default:              send_status(KB_STATUS_BAD_CMD); break;
        }
    }
}
