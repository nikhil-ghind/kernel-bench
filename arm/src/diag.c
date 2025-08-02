/* ADC1 single-conversion reads of the internal temp sensor and VREFINT.
 * Calibration constants per the STM32F407 datasheet (factory cal at 30/110 °C
 * stored in system memory). */
#include "diag.h"
#include "board.h"

#define RCC_BASE      0x40023800u
#define RCC_APB2ENR   (*(volatile uint32_t *)(RCC_BASE + 0x44))

#define ADC1_BASE     0x40012000u
#define ADC_SR        (*(volatile uint32_t *)(ADC1_BASE + 0x00))
#define ADC_CR1       (*(volatile uint32_t *)(ADC1_BASE + 0x04))
#define ADC_CR2       (*(volatile uint32_t *)(ADC1_BASE + 0x08))
#define ADC_SMPR1     (*(volatile uint32_t *)(ADC1_BASE + 0x0C))
#define ADC_SQR3      (*(volatile uint32_t *)(ADC1_BASE + 0x34))
#define ADC_DR        (*(volatile uint32_t *)(ADC1_BASE + 0x4C))
#define ADC_CCR       (*(volatile uint32_t *)(0x40012300u + 0x04))

#define ADC_CR2_ADON  (1u << 0)
#define ADC_CR2_SWSTART (1u << 30)
#define ADC_SR_EOC    (1u << 1)
#define ADC_CCR_TSVREFE (1u << 23)

/* Factory calibration values (read-only, system memory). */
#define TS_CAL1  (*(volatile uint16_t *)0x1FFF7A2Cu)  /* 30°C  @ 3.3V */
#define TS_CAL2  (*(volatile uint16_t *)0x1FFF7A2Eu)  /* 110°C @ 3.3V */
#define VREFINT_CAL (*(volatile uint16_t *)0x1FFF7A2Au)
#define VREFINT_MV  1210u   /* typical VREFINT, mV */

void diag_init(void) {
    RCC_APB2ENR |= (1u << 8);        /* ADC1 clock */
    ADC_CCR |= ADC_CCR_TSVREFE;      /* enable temp sensor + VREFINT */
    /* Long sample time (480 cycles) for the high-impedance internal channels. */
    ADC_SMPR1 |= (7u << ((16 - 10) * 3)) | (7u << ((17 - 10) * 3));
    ADC_CR2 |= ADC_CR2_ADON;
}

static uint16_t adc_read(uint32_t channel) {
    ADC_SQR3 = channel & 0x1F;
    ADC_CR2 |= ADC_CR2_SWSTART;
    while (!(ADC_SR & ADC_SR_EOC)) { }
    return (uint16_t)(ADC_DR & 0xFFF);
}

uint16_t diag_vdda_milli_v(void) {
    const uint16_t vref = adc_read(17);
    if (vref == 0) return 3300;
    /* VDDA = 3.3V_cal * VREFINT_CAL / VREFINT_measured. */
    return (uint16_t)((uint32_t)3300u * VREFINT_CAL / vref);
}

int16_t diag_temp_milli_c(void) {
    const uint16_t raw  = adc_read(16);
    const uint16_t vdda = diag_vdda_milli_v();
    /* Rescale the raw reading to the 3.3V calibration reference. */
    const int32_t scaled = (int32_t)raw * vdda / 3300;
    const int32_t num = (110 - 30) * (scaled - (int32_t)TS_CAL1);
    const int32_t den = (int32_t)TS_CAL2 - (int32_t)TS_CAL1;
    const int32_t deg = (den != 0) ? (num / den + 30) : 25;
    return (int16_t)(deg * 1000);
}
