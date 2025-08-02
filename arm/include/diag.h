/* On-die hardware diagnostics via ADC1: internal temperature sensor (ch16)
 * and VREFINT (ch17), used to recover VDDA. These are the "hardware diagnostic
 * logs" the host correlates against latency/error to watch for thermal drift
 * during a sweep. */
#ifndef KBENCH_DIAG_H
#define KBENCH_DIAG_H

#include <stdint.h>

void    diag_init(void);
int16_t diag_temp_milli_c(void);   /* die temperature, milli-°C */
uint16_t diag_vdda_milli_v(void);  /* analog supply, milli-volts */

#endif /* KBENCH_DIAG_H */
