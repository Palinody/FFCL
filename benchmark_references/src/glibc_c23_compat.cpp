// glibc C23 strtol compatibility shim.
//
// The prebuilt Kokkos/ArborX prefix this project links against was compiled against a glibc that
// redirects strtol() to the C23 __isoc23_strtol entry point. On an older glibc (2.35 here) that
// symbol does not exist, so the static Kokkos libraries fail to link. These wrappers forward to the
// classic entry points. A Kokkos built on the same machine does not need them, and they do no harm
// there.
#include <cstdlib>

// glibc 2.38 added the C23 entry points natively, and there strtol() *is* __isoc23_strtol. Defining the
// wrappers on such a glibc makes std::strtol call itself, so they are only needed on older ones.
#if defined(__GLIBC__) && !__GLIBC_PREREQ(2, 38)

extern "C" {

long __isoc23_strtol(const char* nptr, char** endptr, int base) {
    return std::strtol(nptr, endptr, base);
}
unsigned long __isoc23_strtoul(const char* nptr, char** endptr, int base) {
    return std::strtoul(nptr, endptr, base);
}
long long __isoc23_strtoll(const char* nptr, char** endptr, int base) {
    return std::strtoll(nptr, endptr, base);
}
unsigned long long __isoc23_strtoull(const char* nptr, char** endptr, int base) {
    return std::strtoull(nptr, endptr, base);
}

}  // extern "C"

#endif  // __GLIBC__ && !__GLIBC_PREREQ(2, 38)
