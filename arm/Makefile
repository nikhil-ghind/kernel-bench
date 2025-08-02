# Cortex-M4F firmware build (arm-none-eabi-gcc, no vendor SDK).
#
#   make            -> build/kbench-fw.elf + .bin
#   make flash      -> st-flash write build/kbench-fw.bin 0x08000000
#   make size       -> arm-none-eabi-size on the elf
#
# Host harness lives one level up and builds with CMake; this Makefile is
# firmware-only on purpose so the embedded toolchain stays isolated.

CROSS   ?= arm-none-eabi-
CC      := $(CROSS)gcc
OBJCOPY := $(CROSS)objcopy
SIZE    := $(CROSS)size

TARGET  := kbench-fw
BUILD   := build

CPU     := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CFLAGS  := $(CPU) -std=c11 -Os -g3 -ffunction-sections -fdata-sections \
           -Wall -Wextra -Iinclude
LDFLAGS := $(CPU) -Tstm32f407.ld -nostartfiles -Wl,--gc-sections \
           -specs=nano.specs -lm -Wl,-Map=$(BUILD)/$(TARGET).map

SRC := $(wildcard src/*.c)
OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(SRC))

all: $(BUILD)/$(TARGET).bin size

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/$(TARGET).elf: $(OBJ)
	$(CC) $(OBJ) $(LDFLAGS) -o $@

$(BUILD)/$(TARGET).bin: $(BUILD)/$(TARGET).elf
	$(OBJCOPY) -O binary $< $@

$(BUILD):
	mkdir -p $(BUILD)

size: $(BUILD)/$(TARGET).elf
	$(SIZE) $<

flash: $(BUILD)/$(TARGET).bin
	st-flash write $< 0x08000000

clean:
	rm -rf $(BUILD)

.PHONY: all size flash clean
