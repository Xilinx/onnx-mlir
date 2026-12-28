/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--------------------- FrontendDialectHelper.cpp ----------------------===//
//
// Copyright 2019 The IBM Research Authors.
// Modifications Copyright 2025-2026 Advanced Micro Devices, Inc.
//
// =============================================================================
//
// Helper methods for handling input ONNX models.
//
//===----------------------------------------------------------------------===//

#include "src/Builder/FrontendDialectHelper.hpp"

#include <memory>
#include <mutex>

#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/Diagnostics.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SwapByteOrder.h"
#include "llvm/Support/raw_ostream.h"

#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/OnnxElementsAttrBuilder.hpp"
#include "src/Support/Arrays.hpp"
#include "src/Support/ErrorHandling.hpp"
#include "src/Support/SmallFP.hpp"

using namespace mlir;

namespace onnx_mlir {

namespace {

// Parses unsigned number.
size_t parseOffsetOrLength(const std::string &value) {
  char *end = nullptr;
  size_t offsetOrLength = strtoull(value.c_str(), &end, 0);
  assert(end != value.c_str() && "failed to parse offset or length");
  return offsetOrLength;
}

struct ExternalDataLoc {
  std::string location;
  uint64_t offset = 0;
  uint64_t length = -1; // MemoryBuffer uses -1 to mean infinity

  ExternalDataLoc(const onnx::TensorProto &tp) {
    for (const onnx::StringStringEntryProto &entry : tp.external_data()) {
      assert(entry.has_key() && "external_data entry must have key");
      assert(entry.has_value() && "external_data entry must have value");
      if (entry.key() == "location") {
        location = entry.value();
      } else if (entry.key() == "offset") {
        offset = parseOffsetOrLength(entry.value());
      } else if (entry.key() == "length") {
        length = parseOffsetOrLength(entry.value());
      }
    }
  }
};

// True if the location of a TensorProto::EXTERNAL is in-memory.
bool isInMemoryExternal(std::string_view location) {
  // onnxruntime#12465 kTensorProtoMemoryAddressTag = "*/_ORT_MEM_ADDR_/*"
  return location == "*/_ORT_MEM_ADDR_/*";
}

// A view of part of a shared, whole-file MemoryBuffer; keeps the whole buffer
// alive for as long as the slice is.
class SlicedMemoryBuffer : public llvm::MemoryBuffer {
public:
  SlicedMemoryBuffer(
      std::shared_ptr<const llvm::MemoryBuffer> whole, llvm::StringRef slice)
      : whole(std::move(whole)) {
    init(slice.begin(), slice.end(), /*RequiresNullTerminator=*/false);
  }
  llvm::StringRef getBufferIdentifier() const override {
    return whole->getBufferIdentifier();
  }
  BufferKind getBufferKind() const override { return whole->getBufferKind(); }

private:
  std::shared_ptr<const llvm::MemoryBuffer> whole;
};

// Returns a read-only buffer (mmap'ed if large) for a whole external data
// file. A model typically stores thousands of tensors in one data file, and
// opening it once per tensor is costly on network filesystems. The mapping is
// cached only while some tensor slice still references it.
llvm::ErrorOr<std::shared_ptr<const llvm::MemoryBuffer>>
getWholeExternalDataFile(const std::string &pathStr) {
  static std::mutex mutex;
  static llvm::StringMap<std::weak_ptr<const llvm::MemoryBuffer>> cache;
  SmallString<256> normalized;
  if (std::error_code ec = llvm::sys::fs::real_path(pathStr, normalized))
    return ec;
  std::lock_guard<std::mutex> lock(mutex);
  std::weak_ptr<const llvm::MemoryBuffer> &entry = cache[normalized];
  if (std::shared_ptr<const llvm::MemoryBuffer> whole = entry.lock())
    return whole;
  auto bufferOrError = llvm::MemoryBuffer::getFile(normalized,
      /*IsText=*/false, /*RequiresNullTerminator=*/false,
      /*IsVolatile=*/false);
  if (std::error_code ec = bufferOrError.getError())
    return ec;
  std::shared_ptr<const llvm::MemoryBuffer> whole =
      std::move(bufferOrError.get());
  entry = whole;
  return whole;
}

// Reads external data from file location specified in tensor proto.
// The data is little endian encoded.
// See https://github.com/onnx/onnx/blob/main/docs/ExternalData.md
llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> readExternalData_LE(
    const std::string &externalDataDir, const ExternalDataLoc &loc,
    std::string &errorMessage) {
  assert(!loc.location.empty() && "missing external data location");
  // This should only be used for on-file external data.
  assert(!isInMemoryExternal(loc.location));

  SmallVector<char> path(externalDataDir.begin(), externalDataDir.end());
  llvm::sys::path::append(path, loc.location);
  const std::string pathStr(path.data(), path.size());

  auto wholeOrError = getWholeExternalDataFile(pathStr);
  if (!wholeOrError) {
    llvm::raw_string_ostream message(errorMessage);
    message << "Error " << wholeOrError.getError().message()
            << " reading from file " << pathStr << "\n"
            << "Cannot read external data file";
    return InvalidInputFileAccess;
  }
  std::shared_ptr<const llvm::MemoryBuffer> whole = *wholeOrError;
  const uint64_t fileSize = whole->getBufferSize();
  const uint64_t length =
      loc.length == uint64_t(-1)
          ? (loc.offset <= fileSize ? fileSize - loc.offset : 0)
          : loc.length;
  if (loc.offset > fileSize || length > fileSize - loc.offset) {
    llvm::raw_string_ostream message(errorMessage);
    message << "Error: External data file " << pathStr << " is too small.\n"
            << "  File size: " << fileSize << " bytes\n"
            << "  Required:  " << loc.offset + length
            << " bytes (offset=" << loc.offset << " + length=" << length
            << ")\n"
            << "External data file is truncated or corrupted";
    return InvalidOnnxFormat;
  }
  return std::make_unique<SlicedMemoryBuffer>(
      whole, whole->getBuffer().substr(loc.offset, length));
}

template <typename T>
struct TransformValueToONNXData {
  static const google::protobuf::RepeatedField<int32_t> &data(
      const onnx::TensorProto &tp) {
    // int32_data is used for:
    // int32, uint8, int8, uint16, int16, bool, float_16, bfloat_16,
    // float8e4m3fn, float8e4m3fnuz, float8e5m2, float8e5m2fnuz
    // int4 and uint4 are packed, int32_data stores 2 int4s or uint4s.
    return tp.int32_data();
  }
};

template <>
struct TransformValueToONNXData<double> {
  static const google::protobuf::RepeatedField<double> &data(
      const onnx::TensorProto &tp) {
    return tp.double_data();
  }
};

template <>
struct TransformValueToONNXData<float> {
  static const google::protobuf::RepeatedField<float> &data(
      const onnx::TensorProto &tp) {
    return tp.float_data();
  }
};

template <>
struct TransformValueToONNXData<int64_t> {
  static const google::protobuf::RepeatedField<int64_t> &data(
      const onnx::TensorProto &tp) {
    return tp.int64_data();
  }
};

template <>
struct TransformValueToONNXData<uint32_t> {
  static const google::protobuf::RepeatedField<uint64_t> &data(
      const onnx::TensorProto &tp) {
    return tp.uint64_data();
  }
};

template <>
struct TransformValueToONNXData<uint64_t> {
  static const google::protobuf::RepeatedField<uint64_t> &data(
      const onnx::TensorProto &tp) {
    return tp.uint64_data();
  }
};

template <typename T, typename Range, typename Transformation>
ElementsAttr createElmAttrFromArray(RankedTensorType tensorType,
    const Range &array, const Transformation &transformation) {
  MLIRContext *ctx = tensorType.getContext();
  assert(tensorType.getElementType() == toMlirType<T>(ctx));
  const int64_t numElements = cast<ShapedType>(tensorType).getNumElements();
  return OnnxElementsAttrBuilder(ctx).fromArray<T>(tensorType,
      [array, &transformation, numElements](MutableArrayRef<T> copy) {
        for (int64_t idx = 0; idx < numElements; ++idx)
          transformation(array, copy, idx);
      });
}

// Perform byte swap if system endianness is BE.
// ONNX tensor content raw data is always in LE.
// Don't byte swap single byte types, because that's unnecessary
// and llvm::sys::getSwappedBytes(bool) also happens to be broken.
template <typename T>
constexpr bool shouldSwapLEBytes =
    sizeof(T) > 1 && llvm::endianness::native != llvm::endianness::little;
// Extension of llvm::sys::getSwappedBytes to also handle float_16, bfloat_16.
template <typename T>
T swappedBytes(T x) {
  if constexpr (isSmallFPType<T>)
    return T::bitcastFromUInt(llvm::sys::getSwappedBytes(x.bitcastToUInt()));
  else
    return llvm::sys::getSwappedBytes(x);
}

template <typename FromContainer, typename To, typename Transform>
auto getRangeTransformer(Transform transform) {
  return [transform](FromContainer data, MutableArrayRef<To> output,
             size_t idx) { output[idx] = transform(data[idx]); };
}

// Unpacks packed int4/uint4 bytes (2 values per byte, low nibble first) in a
// tight byte loop. A per-element indirect call here dominated import time for
// large int4-weight models.
template <typename T>
ElementsAttr createInt4ElmAttrFromPackedBytes(
    RankedTensorType tensorType, ArrayRef<char> packed) {
  const int64_t numElements = tensorType.getNumElements();
  return OnnxElementsAttrBuilder(tensorType.getContext())
      .fromArray<T>(tensorType, [packed, numElements](MutableArrayRef<T> dst) {
        assert(packed.size() >= static_cast<size_t>((numElements + 1) / 2));
        const char *const in = packed.data();
        T *const out = dst.data();
        const int64_t numPairs = numElements / 2;
        for (int64_t i = 0; i < numPairs; ++i) {
          out[2 * i] = T::extractFromPacked(in[i], /*isFirst=*/true);
          out[2 * i + 1] = T::extractFromPacked(in[i], /*isFirst=*/false);
        }
        if (numElements % 2)
          out[numElements - 1] =
              T::extractFromPacked(in[numPairs], /*isFirst=*/true);
      });
}

// Decode INT2, UINT2, FP4 and FP6 raw_data or external data from a contiguous
// LSB-first bitstream to one byte per encoding for the attribute builder.
// Packing continues across tensor dimensions. FP6 int32_data is handled
// separately because it stores one encoding per entry.
template <typename T>
ElementsAttr createSubByteElmAttrFromPackedBytes(
    RankedTensorType tensorType, ArrayRef<char> packed) {
  constexpr unsigned width = T::bitwidth;
  const size_t count = tensorType.getNumElements();
  return OnnxElementsAttrBuilder(tensorType.getContext())
      .fromArray<T>(tensorType, [packed, count](MutableArrayRef<T> dst) {
        constexpr unsigned mask = (1u << width) - 1;
        for (size_t i = 0; i < count; ++i) {
          const size_t bit = i * width;
          const unsigned shift = bit % 8;
          unsigned encoding = static_cast<uint8_t>(packed[bit / 8]) >> shift;
          // FP6 encodings can span two bytes; INT2 and FP4 stay within a byte.
          if (shift + width > 8)
            encoding |= static_cast<uint8_t>(packed[bit / 8 + 1])
                        << (8 - shift);
          if constexpr (isSmallFPType<T>)
            dst[i] = T::bitcastFromUInt(encoding & mask);
          else
            dst[i] = T(encoding & mask);
        }
      });
}

template <typename T>
llvm::ErrorOr<ElementsAttr> createElementsAttrFromMemoryBuffer_LE(
    RankedTensorType tensorType, std::unique_ptr<llvm::MemoryBuffer> membuf,
    std::string &errorMessage) {
  MLIRContext *ctx = tensorType.getContext();
  assert(tensorType.getElementType() == toMlirType<T>(ctx));
  auto size = getONNXTensorPayloadSize(tensorType);
  if (failed(size)) {
    llvm::raw_string_ostream(errorMessage)
        << "Cannot compute the external data byte count for tensor type "
        << tensorType
        << ": the shape is invalid or its payload size exceeds the supported "
           "range.";
    return InvalidOnnxFormat;
  }
  if (membuf->getBufferSize() != *size) {
    llvm::raw_string_ostream(errorMessage)
        << "Tensor external data size does not match tensor type " << tensorType
        << ": expected " << *size << " bytes, received "
        << membuf->getBufferSize() << " bytes.";
    return InvalidOnnxFormat;
  }
  if constexpr (isAnyInt4Type<T>) {
    // The buffer already holds packed values (two per byte). Keep them packed
    // and unpack on read instead of expanding to one byte per element here.
    constexpr BType packedBType =
        std::is_same_v<T, int_4> ? BType::PACKED_INT4 : BType::PACKED_UINT4;
    return OnnxElementsAttrBuilder(ctx).fromPackedInt4MemoryBuffer(
        tensorType, packedBType, std::move(membuf));
  } else if constexpr (isAnyInt2Type<T> || isSubByteFPType<T>) {
    return createSubByteElmAttrFromPackedBytes<T>(
        tensorType, asArrayRef(membuf->getBuffer()));
  } else if constexpr (shouldSwapLEBytes<T>) {
    const ArrayRef<T> array = asArrayRef<T>(membuf->getBuffer());
    return createElmAttrFromArray<T>(tensorType, array,
        getRangeTransformer<ArrayRef<T>, T>(swappedBytes<T>));
  } else {
    return OnnxElementsAttrBuilder(ctx).fromMemoryBuffer(
        tensorType, std::move(membuf));
  }
}

template <typename T>
llvm::ErrorOr<ElementsAttr> createElmAttrFromRawBytes_LE(
    RankedTensorType tensorType, ArrayRef<char> bytes,
    std::string &errorMessage) {
  auto size = getONNXTensorPayloadSize(tensorType);
  if (failed(size)) {
    llvm::raw_string_ostream(errorMessage)
        << "Cannot compute the raw_data byte count for tensor type "
        << tensorType
        << ": the shape is invalid or its payload size exceeds the supported "
           "range.";
    return InvalidOnnxFormat;
  }
  if (bytes.size() != *size) {
    llvm::raw_string_ostream(errorMessage)
        << "Tensor raw_data size does not match tensor type " << tensorType
        << ": expected " << *size << " bytes, received " << bytes.size()
        << " bytes.";
    return InvalidOnnxFormat;
  }
  if constexpr (isAnyInt4Type<T>) {
    return createInt4ElmAttrFromPackedBytes<T>(tensorType, bytes);
  } else if constexpr (isAnyInt2Type<T> || isSubByteFPType<T>) {
    return createSubByteElmAttrFromPackedBytes<T>(tensorType, bytes);
  } else {
    const ArrayRef<T> array = castArrayRef<T>(bytes);
    return createElmAttrFromArray<T>(
        tensorType, array, getRangeTransformer<ArrayRef<T>, T>([](T x) {
          if constexpr (shouldSwapLEBytes<T>)
            return swappedBytes<T>(x);
          else
            return x;
        }));
  }
}

// Convert a typed protobuf entry to the tensor's C++ element type. Small
// floating-point formats store bit encodings, so reinterpret those bits
// instead of numerically converting the protobuf integer. Packed entries
// are handled separately by deserializeDatumRange.
template <typename To, typename From>
To deserializeDatum(const From &from) {
  if constexpr (isSmallFPType<To>)
    return To::bitcastFromUInt(from);
  else
    return from;
}

template <typename To, typename From>
void deserializeDatumRange(const google::protobuf::RepeatedField<From> &data,
    MutableArrayRef<To> output, size_t idx) {
  if constexpr (isAnyInt4Type<To>) {
    static_assert(std::is_same_v<From, int32_t>,
        "int4 and uint4 can only be deserialized from int32_data");
    const bool isEven = (idx % 2) == 0;
    // int4 and uint4 are packed, each int32_data stores 2 int4s or uint4s.
    output[idx] = To::extractFromPacked(data[idx / 2], /*isFirst*/ isEven);
  } else if constexpr (isAnyInt2Type<To> || std::is_same_v<To, float_4e2m1>) {
    static_assert(std::is_same_v<From, int32_t>);
    // Each int32_data entry uses its low byte to pack four INT2/UINT2
    // encodings or two FP4 encodings, starting with the least significant bits.
    constexpr unsigned width = To::bitwidth;
    constexpr unsigned perEntry = 8 / width;
    const unsigned encoding = (static_cast<uint32_t>(data[idx / perEntry]) >>
                                  (width * (idx % perEntry))) &
                              ((1u << width) - 1);
    if constexpr (isSmallFPType<To>)
      output[idx] = To::bitcastFromUInt(encoding);
    else
      output[idx] = To(encoding);
  } else {
    output[idx] = deserializeDatum<To, From>(data[idx]);
  }
}

template <typename T, typename U>
llvm::ErrorOr<ElementsAttr> createElmAttrFromProtoData(
    RankedTensorType tensorType, const google::protobuf::RepeatedField<U> &data,
    std::string &errorMessage) {
  if constexpr (isAnyInt2Type<T> || isSubByteFPType<T>) {
    // Typed fields pack INT2/UINT2 and FP4 into each entry's low byte,
    // but FP6 uses one entry per element. Allow a partial final packed entry.
    constexpr unsigned perEntry =
        isAnyInt2Type<T> ? 4 : (std::is_same_v<T, float_4e2m1> ? 2 : 1);
    const int64_t expectedEntries = llvm::divideCeil(
        tensorType.getNumElements(), static_cast<int64_t>(perEntry));
    if (data.size() != expectedEntries) {
      llvm::raw_string_ostream(errorMessage)
          << "Tensor int32_data size does not match tensor type " << tensorType
          << ": expected " << expectedEntries << " entries for "
          << tensorType.getNumElements() << " elements (" << perEntry
          << " elements per entry), received " << data.size() << " entries.";
      return InvalidOnnxFormat;
    }
  }
  if constexpr (std::is_same_v<T, float_6e2m3> ||
                std::is_same_v<T, float_6e3m2>) {
    // FP6 int32_data requires bits 6-31 to be zero. Decoding masks them off,
    // so report malformed entries once per tensor and retain the low six bits.
    if (llvm::any_of(
            data, [](U entry) { return static_cast<uint32_t>(entry) > 63; }))
      emitWarning(UnknownLoc::get(tensorType.getContext()),
          "FP6 int32_data contains nonzero bits above bit 5; "
          "decoding only the low six bits");
  }
  // "Deserialize" the data to the correct bitwidth.
  return createElmAttrFromArray<T>(
      tensorType, data, deserializeDatumRange<T, U>);
}

// Returns ElementsAttr with tp's data.
template <typename T>
llvm::ErrorOr<ElementsAttr> createElmAttr(RankedTensorType tensorType,
    const onnx::TensorProto &tp, const std::string &externalDataDir,
    std::string &errorMessage) {
  if (tp.has_data_location() &&
      tp.data_location() == onnx::TensorProto::EXTERNAL) {
    ExternalDataLoc loc(tp);
    if (isInMemoryExternal(loc.location)) {
      return createElmAttrFromRawBytes_LE<T>(tensorType,
          llvm::ArrayRef(reinterpret_cast<char *>(loc.offset), loc.length),
          errorMessage);
    }
    // Some exporters write length="0" instead of the correct byte count.
    // While not officially supported in onnx, the length can also be computed
    // from the tensor shape and element type so we add support for this "as
    // an extension".
    if (loc.length == 0) {
      auto payloadSize = getONNXTensorPayloadSize(tensorType);
      if (failed(payloadSize)) {
        llvm::raw_string_ostream(errorMessage)
            << "Cannot infer external data length for tensor '" << tp.name()
            << "' with type " << tensorType
            << ": the shape is invalid or its payload size exceeds the "
               "supported range.";
        return InvalidOnnxFormat;
      }
      loc.length = *payloadSize;
    }
    auto buffer = readExternalData_LE(externalDataDir, loc, errorMessage);
    if (!buffer)
      return buffer.getError();
    return createElementsAttrFromMemoryBuffer_LE<T>(
        tensorType, std::move(*buffer), errorMessage);
  }
  if (tp.has_raw_data()) {
    return createElmAttrFromRawBytes_LE<T>(
        tensorType, asArrayRef(tp.raw_data()), errorMessage);
  }
  // Not raw, no need to take care of endianness.
  const auto &data = TransformValueToONNXData<T>::data(tp);
  return createElmAttrFromProtoData<T>(tensorType, data, errorMessage);
}

ElementsAttr createStringElmAttr(
    RankedTensorType tensorType, const onnx::TensorProto &tp) {
  // The string type is different from other data types in that it cannot be
  // raw or external data, it cannot be represented as a DisposableElementsAttr,
  // and it needs to be converted to StringRef (or StringAttr) to construct a
  // DenseElementsAttr.
  assert(!(tp.has_data_location() &&
             tp.data_location() == onnx::TensorProto::EXTERNAL) &&
         "string TensorProto cannot be external data");
  assert(!tp.has_raw_data() && "string TensorProto cannot be raw data");
  auto data = tp.string_data();
  SmallVector<StringRef> copy(data.begin(), data.end());
  return DenseElementsAttr::get(tensorType, ArrayRef(copy));
}

} // namespace

llvm::ErrorOr<std::shared_ptr<const llvm::MemoryBuffer>> getExternalDataFile(
    StringRef path) {
  return getWholeExternalDataFile(path.str());
}

llvm::ErrorOr<ElementsAttr> externalTensorBytesToElmAttr(RankedTensorType type,
    std::shared_ptr<const llvm::MemoryBuffer> buffer, uint64_t offset,
    uint64_t length, std::string &errorMessage) {
  if (!buffer) {
    errorMessage =
        "Cannot decode external tensor data: no memory buffer was provided.";
    return InvalidOnnxFormat;
  }
  if (offset > buffer->getBufferSize() ||
      length > buffer->getBufferSize() - offset) {
    llvm::raw_string_ostream(errorMessage)
        << "External tensor byte range exceeds the available buffer: offset="
        << offset << ", length=" << length
        << ", buffer size=" << buffer->getBufferSize() << " bytes.";
    return InvalidOnnxFormat;
  }
  auto bytes = buffer->getBuffer().substr(offset, length);
  return dispatchByBType(
      btypeOfMlirType(type.getElementType()), [&](auto btype) {
        using T = CppType<btype>;
        return createElementsAttrFromMemoryBuffer_LE<T>(type,
            std::make_unique<SlicedMemoryBuffer>(buffer, bytes), errorMessage);
      });
}

llvm::ErrorOr<ElementsAttr> externalTensorBytesToElmAttr(
    RankedTensorType type, ArrayRef<char> bytes, std::string &errorMessage) {
  return dispatchByBType(
      btypeOfMlirType(type.getElementType()), [&](auto btype) {
        using T = CppType<btype>;
        return createElmAttrFromRawBytes_LE<T>(type, bytes, errorMessage);
      });
}

llvm::ErrorOr<ElementsAttr> onnxTensorProtoToElmAttr(MLIRContext *ctx,
    const std::string &externalDataDir, const onnx::TensorProto &tp,
    std::string &errorMessage) {
  // Tensor dimensions.
  ArrayRef<int64_t> tensorDims(tp.dims().data(), tp.dims().size());
  if (tp.data_type() == onnx::TensorProto::STRING) {
    Type elmType = ONNXStringType::get(ctx);
    auto tensorType = RankedTensorType::get(tensorDims, elmType);
    return createStringElmAttr(tensorType, tp);
  }
  BType btype = btypeOfOnnxDataType(tp.data_type());
  Type elmType = mlirTypeOfBType(btype, ctx);
  auto tensorType = RankedTensorType::get(tensorDims, elmType);
  return dispatchByBType(btype, [&](auto btype) {
    using cpptype = CppType<btype>;
    return createElmAttr<cpptype>(
        tensorType, tp, externalDataDir, errorMessage);
  });
}

} // namespace onnx_mlir
