/* Writes A B R CARRY (hex, most significant limb first) for several sizes and
 * all patterns, so tests/check_seq.py can check add_seq with Python. */
#include "common.h"
#include "adders.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: test_seq OUTFILE\n"); return 1; }
    FILE *f = fopen(argv[1], "w");
    if (!f) { perror(argv[1]); return 1; }
    size_t sizes[] = { 1, 2, 3, 37, 1000 };
    for (int s = 0; s < 5; s++) for (int pat = 0; pat < 3; pat++) {
        size_t n = sizes[s];
        limb_t *a = alloc_limbs(n), *b = alloc_limbs(n), *r = alloc_limbs(n);
        fill_operands(a, b, n, (enum pattern)pat, 99 + s);
        limb_t c = add_seq(r, a, b, n, 0);
        const limb_t *v[3] = { a, b, r };
        for (int k = 0; k < 3; k++) {
            for (size_t i = n; i-- > 0;) fprintf(f, "%016llx", (unsigned long long)v[k][i]);
            fprintf(f, k < 2 ? " " : " %llu\n", (unsigned long long)c);
        }
        free(a); free(b); free(r);
    }
    fclose(f);
    return 0;
}
