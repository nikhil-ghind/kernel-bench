/* STM32F407 (Cortex-M4F) board definitions for the kbench firmware.
 * Minimal CMSIS-style register map — only what the firmware touches, so the
 * build needs no vendor SDK. Addresses per RM0090. */
#ifndef KBENCH_BOARD_H
#define KBENCH_BOARD_H

#include <stdint.h>

#define HSE_HZ        8000000u    /* on-board crystal */
#define SYSCLK_HZ     168000000u  /* PLL target after clock_init() */
#define APB1_HZ       42000000u
#define APB2_HZ       84000000u
#define UART_BAUD     921600u

/* Largest single-head problem the 192 KB SRAM can hold (Q,K,V,O fp32 + score
 * row). seq=256, dim=64 => 4*256*64*4 = 256 KB > SRAM, so the firmware streams
 * keys and keeps only one score row — see attention_q15.c. This caps the
 * accepted (seq*dim). */
#define KB_MAX_SEQ    256u
#define KB_MAX_DIM    64u
#define KB_MAX_FLOATS (3u * KB_MAX_SEQ * KB_MAX_DIM)

/* DWT cycle counter (Cortex-M debug unit). */
#define DWT_CTRL      (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT    (*(volatile uint32_t *)0xE0001004u)
#define DEM_CR        (*(volatile uint32_t *)0xE000EDFCu)
#define DEM_CR_TRCENA (1u << 24)
#define DWT_CTRL_CYCEN (1u << 0)

static inline void dwt_cycle_init(void) {
    DEM_CR   |= DEM_CR_TRCENA;
    DWT_CYCCNT = 0;
    DWT_CTRL |= DWT_CTRL_CYCEN;
}
static inline uint32_t dwt_now(void) { return DWT_CYCCNT; }

#endif /* KBENCH_BOARD_H */
