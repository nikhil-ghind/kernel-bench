/* STM32F407VG: 1 MB flash @ 0x08000000, 128 KB SRAM @ 0x20000000
 * (+ 64 KB CCM at 0x10000000, unused here). The Q15 scratch buffers in BSS are
 * sized to fit this 128 KB main SRAM. */
ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 1024K
    SRAM  (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}

_estack = ORIGIN(SRAM) + LENGTH(SRAM);

SECTIONS
{
    .isr_vector : { KEEP(*(.isr_vector)) } > FLASH

    .text : {
        *(.text*)
        *(.rodata*)
        . = ALIGN(4);
        _etext = .;
    } > FLASH

    _sidata = LOADADDR(.data);
    .data : {
        . = ALIGN(4);
        _sdata = .;
        *(.data*)
        . = ALIGN(4);
        _edata = .;
    } > SRAM AT > FLASH

    .bss : {
        . = ALIGN(4);
        _sbss = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > SRAM

    /* Heap/stack guard: ensure scratch + stack fit. */
    ._user_heap_stack : {
        . = ALIGN(8);
        . = . + 0x400;   /* 1 KB min heap (newlib-nano sbrk) */
        . = . + 0x800;   /* 2 KB min stack */
        . = ALIGN(8);
    } > SRAM
}
