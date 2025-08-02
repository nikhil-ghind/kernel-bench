/* Minimal newlib stubs so the float/math code links on bare metal. We only need
 * _sbrk for any libm scratch; the rest trap or no-op. */
#include <sys/stat.h>
#include <stdint.h>

extern uint32_t _ebss;
static uint8_t *s_heap = 0;

void *_sbrk(int incr) {
    extern uint32_t _estack;
    if (s_heap == 0) s_heap = (uint8_t *)&_ebss;
    uint8_t *prev = s_heap;
    /* Leave 2 KB headroom below the stack top. */
    if (s_heap + incr > (uint8_t *)&_estack - 0x800) return (void *)-1;
    s_heap += incr;
    return prev;
}

int _write(int fd, const char *buf, int len) { (void)fd; (void)buf; return len; }
int _read(int fd, char *buf, int len)        { (void)fd; (void)buf; (void)len; return 0; }
int _close(int fd)                           { (void)fd; return -1; }
int _fstat(int fd, struct stat *st)          { (void)fd; st->st_mode = S_IFCHR; return 0; }
int _isatty(int fd)                          { (void)fd; return 1; }
int _lseek(int fd, int off, int whence)      { (void)fd; (void)off; (void)whence; return 0; }
void _exit(int code)                         { (void)code; for (;;) { } }
int _getpid(void)                            { return 1; }
int _kill(int pid, int sig)                  { (void)pid; (void)sig; return -1; }
