    case M_CLA_KSS:
        k_cla_reduce_s<0><<<(unsigned)nb, TPB>>>(d.a, d.b, n, d.bsum);
        k_scan_bsum<<<1, T2>>>(d.bsum, nb, d.cout);
        k_cla_add_s<0><<<(unsigned)nb, TPB>>>(d.a, d.b, d.r, n, d.bsum); break;
    case M_CLA_BK:
        k_cla_reduce_s<1><<<(unsigned)nb, TPB>>>(d.a, d.b, n, d.bsum);
        k_scan_bsum<<<1, T2>>>(d.bsum, nb, d.cout);
        k_cla_add_s<1><<<(unsigned)nb, TPB>>>(d.a, d.b, d.r, n, d.bsum); break;
