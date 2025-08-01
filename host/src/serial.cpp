#include "kbench/serial.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

namespace kbench {

Serial::~Serial() { close(); }

int Serial::baud_constant(int baud) {
    switch (baud) {
        case 9600:    return B9600;
        case 19200:   return B19200;
        case 38400:   return B38400;
        case 57600:   return B57600;
        case 115200:  return B115200;
        case 230400:  return B230400;
        case 460800:  return B460800;
        case 921600:  return B921600;
        default:      return -1;
    }
}

bool Serial::open(const std::string& device, int baud, int read_timeout_ds) {
    const int speed = baud_constant(baud);
    if (speed < 0) { err_ = "unsupported baud rate"; return false; }

    fd_ = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_SYNC);
    if (fd_ < 0) { err_ = std::string("open: ") + std::strerror(errno); return false; }

    termios tty{};
    if (tcgetattr(fd_, &tty) != 0) { err_ = std::strerror(errno); close(); return false; }

    cfsetospeed(&tty, speed);
    cfsetispeed(&tty, speed);

    // 8N1, no flow control, raw mode.
    tty.c_cflag = (tty.c_cflag & ~CSIZE) | CS8;
    tty.c_cflag |= (CLOCAL | CREAD);
    tty.c_cflag &= ~(PARENB | PARODD);
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CRTSCTS;
    cfmakeraw(&tty);

    tty.c_cc[VMIN]  = 0;                 // non-canonical: return on timeout
    tty.c_cc[VTIME] = read_timeout_ds;   // deciseconds inter-byte timeout

    if (tcsetattr(fd_, TCSANOW, &tty) != 0) {
        err_ = std::strerror(errno);
        close();
        return false;
    }
    tcflush(fd_, TCIOFLUSH);
    return true;
}

void Serial::close() {
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

bool Serial::write_all(const uint8_t* data, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t w = ::write(fd_, data + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            err_ = std::string("write: ") + std::strerror(errno);
            return false;
        }
        off += static_cast<size_t>(w);
    }
    return true;
}

bool Serial::read_exact(uint8_t* dst, size_t n) {
    size_t off = 0;
    while (off < n) {
        ssize_t r = ::read(fd_, dst + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            err_ = std::string("read: ") + std::strerror(errno);
            return false;
        }
        if (r == 0) { err_ = "read timeout"; return false; }
        off += static_cast<size_t>(r);
    }
    return true;
}

}  // namespace kbench
