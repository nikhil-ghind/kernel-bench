/* USART2 on PA2 (TX) / PA3 (RX), AF7. Polled, no DMA — the link is the
 * throughput bottleneck by design, and we want the DWT cycle window to cover
 * only the compute, not the transfer. */
#include "uart.h"
#include "board.h"

/* --- minimal register map (RM0090) --- */
#define RCC_BASE    0x40023800u
#define RCC_AHB1ENR (*(volatile uint32_t *)(RCC_BASE + 0x30))
#define RCC_APB1ENR (*(volatile uint32_t *)(RCC_BASE + 0x40))

#define GPIOA_BASE  0x40020000u
#define GPIOA_MODER (*(volatile uint32_t *)(GPIOA_BASE + 0x00))
#define GPIOA_AFRL  (*(volatile uint32_t *)(GPIOA_BASE + 0x20))

#define USART2_BASE 0x40004400u
#define USART2_SR   (*(volatile uint32_t *)(USART2_BASE + 0x00))
#define USART2_DR   (*(volatile uint32_t *)(USART2_BASE + 0x04))
#define USART2_BRR  (*(volatile uint32_t *)(USART2_BASE + 0x08))
#define USART2_CR1  (*(volatile uint32_t *)(USART2_BASE + 0x0C))

#define SR_RXNE  (1u << 5)
#define SR_TXE   (1u << 7)
#define CR1_UE   (1u << 13)
#define CR1_TE   (1u << 3)
#define CR1_RE   (1u << 2)

void uart_init(uint32_t baud) {
    RCC_AHB1ENR |= (1u << 0);   /* GPIOA clock */
    RCC_APB1ENR |= (1u << 17);  /* USART2 clock */

    /* PA2/PA3 -> alternate function (MODER = 0b10), AF7 (USART2). */
    GPIOA_MODER &= ~((3u << (2 * 2)) | (3u << (3 * 2)));
    GPIOA_MODER |=  ((2u << (2 * 2)) | (2u << (3 * 2)));
    GPIOA_AFRL  &= ~((0xFu << (2 * 4)) | (0xFu << (3 * 4)));
    GPIOA_AFRL  |=  ((7u << (2 * 4)) | (7u << (3 * 4)));

    /* Oversampling by 16: BRR = fck / baud (USART2 is on APB1). */
    USART2_BRR = (APB1_HZ + baud / 2u) / baud;
    USART2_CR1 = CR1_UE | CR1_TE | CR1_RE;
}

void uart_putc(uint8_t c) {
    while (!(USART2_SR & SR_TXE)) { }
    USART2_DR = c;
}

uint8_t uart_getc(void) {
    while (!(USART2_SR & SR_RXNE)) { }
    return (uint8_t)(USART2_DR & 0xFF);
}

void uart_write(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) uart_putc(p[i]);
}
