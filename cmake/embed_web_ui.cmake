# Converts INPUT_FILE into a C++ header (OUTPUT_FILE) with an embedded byte array.
if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "INPUT_FILE and OUTPUT_FILE must be defined")
endif()

file(READ "${INPUT_FILE}" HEX_CONTENT HEX)
string(LENGTH "${HEX_CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")

# Insert "0x" prefix and ", " separator for every byte (2 hex chars), with line wraps.
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," C_ARRAY "${HEX_CONTENT}")
string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){16})" "\\1\n    " C_ARRAY "${C_ARRAY}")

get_filename_component(OUT_DIR "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${OUT_DIR}")

file(WRITE "${OUTPUT_FILE}"
"// Auto-generated from ${INPUT_FILE} — do not edit manually.\n"
"#pragma once\n"
"#include <cstddef>\n\n"
"namespace museglimmer {\n\n"
"inline constexpr unsigned char kWebUiHtml[${BYTE_LEN}] = {\n"
"    ${C_ARRAY}\n"
"};\n"
"inline constexpr size_t kWebUiHtmlSize = ${BYTE_LEN};\n\n"
"} // namespace museglimmer\n"
)
