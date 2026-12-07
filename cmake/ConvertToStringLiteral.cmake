# cmake -DIN=file -DOUT=file.inc -P ConvertToStringLiteral.cmake: the file IN as a raw string literal, written to OUT
# note that the d-char-sequence of raw string literal, _TESTU01_GPU_LIT must fit in 16 chars
file(READ ${IN} text)
file(WRITE ${OUT}.tmp "R\"_TESTU01_GPU_LIT(${text})_TESTU01_GPU_LIT\"\n")
file(RENAME ${OUT}.tmp ${OUT})
