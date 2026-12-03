"""Regenerate the frozen analyzer table: python3 generate_unicode.py /path/to/sqlite3.c"""

import argparse
from pathlib import Path
import subprocess
import tempfile


# The amalgamation contains the generated Unicode 6.1 category and folding
# functions. Compile just these functions and enumerate their finite output.
PRELUDE = """\
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int64_t i64;
#define ArraySize(X) ((int)(sizeof(X) / sizeof(X[0])))
"""

ENUMERATE_RANGES = r"""
int main(void) {
    u8 categories[32] = {0};
    sqlite3Fts5UnicodeCatParse("L*", categories);
    sqlite3Fts5UnicodeCatParse("N*", categories);
    sqlite3Fts5UnicodeCatParse("Co", categories);
    int last_mode = -1, last_delta = -1;
    for (int cp = 0; cp < 0x110000; cp++) {
        int mode = categories[sqlite3Fts5UnicodeCategory(cp)] ? 1 :
                   sqlite3Fts5UnicodeIsdiacritic(cp) ? 2 : 0;
        int fold = sqlite3Fts5UnicodeFold(cp, 1);
        int delta = mode ? (fold ? fold - cp : -2000000) : 0;
        if (mode != last_mode || delta != last_delta) {
            printf("    (%d, %d, %d),\n", cp, mode, delta);
        }
        last_mode = mode;
        last_delta = delta;
    }
}
"""

HEADER = """\
// Frozen Unicode 6.1 token classes and case/diacritic fold deltas.
// Generated from the public-domain SQLite 3.51.2 amalgamation by generate_unicode.py.
// Unicode Character Database copyright © 1991–2012 Unicode, Inc. See Unicode-LICENSE.txt.
pub(super) static RANGES: &[(u32, u8, i32)] = &[
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amalgamation", type=Path)
    source = parser.parse_args().amalgamation.read_text()
    if '#define SQLITE_VERSION        "3.51.2"' not in source:
        parser.error("expected the SQLite 3.51.2 amalgamation")
    start = source.index("static int fts5_remove_diacritic(")
    last = source.index("static void sqlite3Fts5UnicodeAscii(u8 *aArray", start)
    end = source.index("\n}", last) + 2

    with tempfile.TemporaryDirectory() as tmp:
        program = Path(tmp) / "unicode.c"
        binary = Path(tmp) / "unicode"
        program.write_text(PRELUDE + source[start:end] + ENUMERATE_RANGES)
        subprocess.run(["cc", "-O2", program, "-o", binary], check=True)
        ranges = subprocess.check_output([binary], text=True)

    Path(__file__).with_name("unicode_table.rs").write_text(HEADER + ranges + "];\n")


if __name__ == "__main__":
    main()
