/* Blocking USART2 driver (PA2/PA3) for the host link. */
#ifndef KBENCH_UART_H
#define KBENCH_UART_H

#include <stdint.h>
#include <stddef.h>

void    uart_init(uint32_t baud);
void    uart_putc(uint8_t c);
uint8_t uart_getc(void);                 /* blocking */
void    uart_write(const uint8_t *p, size_t n);

#endif /* KBENCH_UART_H */
