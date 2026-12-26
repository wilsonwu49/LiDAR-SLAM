#include "stm32l4xx.h"

static volatile uint32_t ms;

void SysTick_Handler(void)
{
    ms++;
}

static void delay_ms(uint32_t t)
{
    uint32_t start = ms;
    while (ms - start < t) {
    }
}

int main(void)
{
    SysTick_Config(SystemCoreClock / 1000);

    RCC->AHB2ENR |= RCC_AHB2ENR_GPIOBEN;
    (void)RCC->AHB2ENR;
    GPIOB->MODER = (GPIOB->MODER & ~GPIO_MODER_MODE3) | GPIO_MODER_MODE3_0;

    while (1) {
        GPIOB->ODR ^= GPIO_ODR_OD3;
        delay_ms(500);
    }
}
