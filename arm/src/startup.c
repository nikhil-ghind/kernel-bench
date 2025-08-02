/* Reset vector, vector table, .data/.bss init and the 168 MHz PLL bring-up for
 * the STM32F407. No vendor SDK — just the registers we need. */
#include <stdint.h>
#include "board.h"

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern int main(void);

void Reset_Handler(void);
void Default_Handler(void);

/* Cortex-M4 + a handful of STM32 IRQs, padded so the table size is valid.
 * Everything but Reset traps in Default_Handler. */
__attribute__((section(".isr_vector"), used))
void (*const g_vectors[])(void) = {
    (void (*)(void))(&_estack),  /* initial SP */
    Reset_Handler,               /* Reset */
    Default_Handler,             /* NMI */
    Default_Handler,             /* HardFault */
    Default_Handler,             /* MemManage */
    Default_Handler,             /* BusFault */
    Default_Handler,             /* UsageFault */
    0, 0, 0, 0,                  /* reserved */
    Default_Handler,             /* SVCall */
    Default_Handler,             /* DebugMon */
    0,                           /* reserved */
    Default_Handler,             /* PendSV */
    Default_Handler,             /* SysTick */
};

/* --- RCC / FLASH for the PLL --- */
#define RCC_BASE     0x40023800u
#define RCC_CR       (*(volatile uint32_t *)(RCC_BASE + 0x00))
#define RCC_PLLCFGR  (*(volatile uint32_t *)(RCC_BASE + 0x04))
#define RCC_CFGR     (*(volatile uint32_t *)(RCC_BASE + 0x08))
#define FLASH_ACR    (*(volatile uint32_t *)0x40023C00u)

void clock_init(void) {
    /* HSE on */
    RCC_CR |= (1u << 16);
    while (!(RCC_CR & (1u << 17))) { }

    /* 5 wait states + prefetch for 168 MHz @ 3.3V */
    FLASH_ACR = (1u << 8) | (1u << 9) | (1u << 10) | 5u;

    /* PLL: M=8, N=336, P=2, Q=7  => SYSCLK = 8MHz/8*336/2 = 168 MHz */
    RCC_PLLCFGR = (8u) | (336u << 6) | (0u << 16) | (1u << 22) | (7u << 24);
    RCC_CR |= (1u << 24);                       /* PLL on */
    while (!(RCC_CR & (1u << 25))) { }

    /* AHB=/1, APB1=/4 (42 MHz), APB2=/2 (84 MHz) */
    RCC_CFGR |= (5u << 10) | (4u << 13);
    RCC_CFGR |= (2u << 0);                       /* switch to PLL */
    while (((RCC_CFGR >> 2) & 3u) != 2u) { }
}

void Reset_Handler(void) {
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;       /* copy .data from flash */
    for (dst = &_sbss; dst < &_ebss;) *dst++ = 0; /* zero .bss */

    /* Enable the FPU (CP10/CP11 full access) before any float runs. */
    *(volatile uint32_t *)0xE000ED88u |= (0xFu << 20);

    main();
    for (;;) { }
}

void Default_Handler(void) { for (;;) { } }
