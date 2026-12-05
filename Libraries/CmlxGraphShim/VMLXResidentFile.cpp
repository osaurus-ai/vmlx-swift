#include "VMLXResidentFile.h"
#include "mlx/c/private/mlx.h"
#include "mlx/c/error.h"
#include "mlx/allocator.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

extern "C" int vmlx_resident_file_array(
    void **result, int32_t fd, uint64_t offset, size_t length,
    const int32_t *dims, int32_t rank, int32_t type) {
  try {
#ifndef _WIN32
    using namespace mlx::core;
    if (!result || !length || fd < 0 || rank < 0 || rank > 32 || (rank && !dims))
      throw std::invalid_argument("[resident_file] invalid arguments");
    const auto dtype = mlx_dtype_to_cpp(static_cast<mlx_dtype>(type));
    size_t bytes = size_of(dtype);
    Shape shape;
    for (int i = 0; i < rank; ++i) {
      if (dims[i] < 0 || (dims[i] && bytes > std::numeric_limits<size_t>::max() / size_t(dims[i])))
        throw std::invalid_argument("[resident_file] invalid or overflowing shape");
      bytes *= size_t(dims[i]);
      shape.push_back(dims[i]);
    }
    struct stat before{};
    if (fstat(fd, &before) || !S_ISREG(before.st_mode) || before.st_size < 0 ||
        bytes != length || offset > uint64_t(before.st_size) ||
        length > uint64_t(before.st_size) - offset)
      throw std::invalid_argument("[resident_file] invalid tensor span");
#ifdef __APPLE__
    if (fcntl(fd, F_NOCACHE, 1))
      throw std::runtime_error("[resident_file] cannot disable filesystem data caching");
#endif
    array tensor(allocator::malloc(length), shape, dtype);  // allocator::Data frees it if this throws
    auto destination = tensor.data<char>();
    auto read = [&](char *out, size_t count, uint64_t position) {
      while (count) {
        const auto n = pread(fd, out, std::min(count, size_t(8 * 1024 * 1024)), off_t(position));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("[resident_file] short or failed read");
        out += n; position += n; count -= size_t(n);
      }
    };
    // Only the unaligned head/tail need a page-sized temporary. The aligned
    // middle is read straight into MLX storage, without Foundation/Data copies.
    const size_t page = size_t(getpagesize());
    std::vector<char> edge(page);
    uint64_t position = offset;
    size_t remaining = length;
    if (remaining && position % page) {
      const auto start = position - position % page;
      const auto available = std::min(uint64_t(page), uint64_t(before.st_size) - start);
      read(edge.data(), size_t(available), start);
      const auto n = std::min(remaining, size_t(available - position % page));
      std::memcpy(destination, edge.data() + position % page, n);
      destination += n; position += n; remaining -= n;
    }
    const auto middle = remaining - remaining % page;
    read(destination, middle, position);
    destination += middle; position += middle; remaining -= middle;
    if (remaining) {
      const auto available = std::min(uint64_t(page), uint64_t(before.st_size) - position);
      read(edge.data(), size_t(available), position);
      std::memcpy(destination, edge.data(), remaining);
    }
    struct stat after{};
    if (fstat(fd, &after) || before.st_dev != after.st_dev ||
        before.st_ino != after.st_ino || before.st_size != after.st_size)
      throw std::runtime_error("[resident_file] source changed during read");
#ifdef __APPLE__
    if (before.st_mtimespec.tv_sec != after.st_mtimespec.tv_sec ||
        before.st_mtimespec.tv_nsec != after.st_mtimespec.tv_nsec ||
        before.st_ctimespec.tv_sec != after.st_ctimespec.tv_sec ||
        before.st_ctimespec.tv_nsec != after.st_ctimespec.tv_nsec)
      throw std::runtime_error("[resident_file] source modified during read");
#endif
    mlx_array output{*result};
    mlx_array_set_(output, std::move(tensor));
    *result = output.ctx;
    return 0;
#else
    throw std::runtime_error("[resident_file] unsupported on Windows");
#endif
  } catch (const std::exception& e) { mlx_error(e.what()); return 1; }
}

extern "C" int vmlx_resident_file_arrays_batch(
    void **results, int32_t fd, const uint64_t *offsets, const size_t *lengths,
    const int32_t *dims_flat, const int32_t *rank_offsets, const int32_t *ranks,
    const int32_t *dtypes, int32_t count) {
  try {
#ifndef _WIN32
    using namespace mlx::core;
    if (count < 0 || fd < 0)
      throw std::invalid_argument("[resident_file_batch] invalid arguments");
    if (count == 0) return 0;
    if (!results || !offsets || !lengths || !rank_offsets || !ranks || !dtypes)
      throw std::invalid_argument("[resident_file_batch] null buffer argument");

    struct stat before{};
    if (fstat(fd, &before) || !S_ISREG(before.st_mode) || before.st_size < 0)
      throw std::invalid_argument("[resident_file_batch] invalid file descriptor");
    const uint64_t file_size = uint64_t(before.st_size);
#ifdef __APPLE__
    if (fcntl(fd, F_NOCACHE, 1))
      throw std::runtime_error("[resident_file_batch] cannot disable filesystem data caching");
#endif

    // Validate every requested span & shape before allocating or reading.
    const size_t n = size_t(count);
    std::vector<Shape> shapes(n);
    std::vector<Dtype> cpp_dtypes(n, float32);
    std::vector<int32_t> order(n);
    for (int32_t i = 0; i < count; ++i) {
      order[size_t(i)] = i;
      const int32_t r = ranks[i];
      const size_t len = lengths[i];
      const uint64_t off = offsets[i];
      if (!len || r < 0 || r > 32 || (r && !dims_flat))
        throw std::invalid_argument("[resident_file_batch] invalid tensor rank or length");
      const auto dtype = mlx_dtype_to_cpp(static_cast<mlx_dtype>(dtypes[i]));
      cpp_dtypes[size_t(i)] = dtype;
      size_t bytes = size_of(dtype);
      Shape shape;
      shape.reserve(size_t(r));
      const int32_t roff = rank_offsets[i];
      for (int32_t j = 0; j < r; ++j) {
        const int32_t d = dims_flat[roff + j];
        if (d < 0 || (d && bytes > std::numeric_limits<size_t>::max() / size_t(d)))
          throw std::invalid_argument("[resident_file_batch] invalid or overflowing shape");
        bytes *= size_t(d);
        shape.push_back(d);
      }
      if (bytes != len || off > file_size || len > file_size - off)
        throw std::invalid_argument("[resident_file_batch] invalid tensor span");
      shapes[size_t(i)] = std::move(shape);
    }

    // Stream in ascending file-offset order so multi-thousand-tensor shards become pure sequential I/O.
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return offsets[a] < offsets[b];
    });

    auto pread_all = [&](char *out, size_t nbytes, uint64_t position) {
      while (nbytes) {
        const auto n = pread(fd, out, std::min(nbytes, size_t(8 * 1024 * 1024)), off_t(position));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("[resident_file_batch] short or failed read");
        out += n;
        position += uint64_t(n);
        nbytes -= size_t(n);
      }
    };

    const size_t page = size_t(getpagesize());
    const size_t kWindowBytes = 4 * 1024 * 1024;  // 4 MiB page-aligned streaming window
    std::vector<char> win;
    uint64_t win_start = 0;
    size_t win_valid = 0;

    auto fill_window = [&](uint64_t aligned_pos) {
      if (win.empty()) win.resize(kWindowBytes);
      const size_t to_read = size_t(std::min<uint64_t>(uint64_t(kWindowBytes), file_size - aligned_pos));
      pread_all(win.data(), to_read, aligned_pos);
      win_start = aligned_pos;
      win_valid = to_read;
    };

    std::vector<std::unique_ptr<array>> staged(n);
    for (int32_t idx : order) {
      const uint64_t off = offsets[idx];
      const size_t len = lengths[idx];
      auto tensor = std::make_unique<array>(
          allocator::malloc(len), shapes[size_t(idx)], cpp_dtypes[size_t(idx)]);
      char *dst = tensor->data<char>();
      uint64_t pos = off;
      size_t rem = len;

      // Serve any prefix already inside the current 4 MiB page-aligned window (0 syscalls).
      if (win_valid && pos >= win_start && pos < win_start + win_valid) {
        const size_t avail = size_t(std::min<uint64_t>(uint64_t(rem), (win_start + win_valid) - pos));
        std::memcpy(dst, win.data() + (pos - win_start), avail);
        dst += avail;
        pos += avail;
        rem -= avail;
      }

      if (rem >= kWindowBytes) {
        // Large tensor: align head via window, stream aligned interior directly into MLX storage.
        if (pos % page) {
          const uint64_t aligned = pos - (pos % page);
          fill_window(aligned);
          const size_t avail = size_t(std::min<uint64_t>(uint64_t(rem), (win_start + win_valid) - pos));
          std::memcpy(dst, win.data() + (pos - win_start), avail);
          dst += avail;
          pos += avail;
          rem -= avail;
        }
        const size_t middle = rem - (rem % page);
        if (middle) {
          pread_all(dst, middle, pos);
          dst += middle;
          pos += middle;
          rem -= middle;
        }
      }

      while (rem > 0) {
        if (!(win_valid && pos >= win_start && pos < win_start + win_valid)) {
          const uint64_t aligned = pos - (pos % page);
          fill_window(aligned);
        }
        const size_t avail = size_t(std::min<uint64_t>(uint64_t(rem), (win_start + win_valid) - pos));
        std::memcpy(dst, win.data() + (pos - win_start), avail);
        dst += avail;
        pos += avail;
        rem -= avail;
      }

      staged[size_t(idx)] = std::move(tensor);
    }

    struct stat after{};
    if (fstat(fd, &after) || before.st_dev != after.st_dev ||
        before.st_ino != after.st_ino || before.st_size != after.st_size)
      throw std::runtime_error("[resident_file_batch] source changed during read");
#ifdef __APPLE__
    if (before.st_mtimespec.tv_sec != after.st_mtimespec.tv_sec ||
        before.st_mtimespec.tv_nsec != after.st_mtimespec.tv_nsec ||
        before.st_ctimespec.tv_sec != after.st_ctimespec.tv_sec ||
        before.st_ctimespec.tv_nsec != after.st_ctimespec.tv_nsec)
      throw std::runtime_error("[resident_file_batch] source modified during read");
#endif

    for (int32_t i = 0; i < count; ++i) {
      mlx_array output{results[i]};
      mlx_array_set_(output, std::move(*staged[size_t(i)]));
      results[i] = output.ctx;
    }
    return 0;
#else
    throw std::runtime_error("[resident_file_batch] unsupported on Windows");
#endif
  } catch (const std::exception& e) { mlx_error(e.what()); return 1; }
}
