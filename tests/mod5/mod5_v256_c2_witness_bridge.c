#include <float.h>
#include <stdint.h>
#include <string.h>

void et_mod5_v256_c2_test_store_loss_v1(uint8_t output[8], double loss) {
  _Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
                 "binary64 loss required");
  uint64_t bits;
  memcpy(&bits, &loss, sizeof(bits));
  for (unsigned index = 0; index < 8; ++index)
    output[index] = (uint8_t)(bits >> (8u * index));
}
