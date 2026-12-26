/*
 * SPDX-License-Identifier: Apache-2.0
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
 */

//===================-- TestDisposableElementsAttr.cpp --=====================//
//
// Tests DisposableElementsAttr.
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ElementsAttr/DisposableElementsAttr.hpp"
#include "src/Dialect/ONNX/ElementsAttr/DisposablePool.hpp"
#include "src/Dialect/ONNX/ElementsAttr/ElementsAttrBuilder.hpp"
#include "src/Dialect/ONNX/ElementsAttr/ElementsAttrHelper.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/OnnxElementsAttrBuilder.hpp"
#include "src/Support/Arrays.hpp"

#include "mlir/IR/Builders.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

using namespace mlir;
using namespace onnx_mlir;

namespace {

bool near(double a, double b) { return fabs(a - b) < 1e-6; }

template <typename CPPTY>
bool eq(CPPTY a, CPPTY b) {
  if constexpr (isSmallFPType<CPPTY>)
    return a.toFloat() == b.toFloat();
  else
    return a == b;
}

bool forAllBTypes(std::function<bool(BType)> predicate) {
  bool result = true;
  // Only iterate up to INT4: dispatchByBType(), used by the predicates below,
  // does not handle the packed markers (see test_packed_int4()) or the unused
  // values between INT4 and them.
  for (BType d = static_cast<BType>(0); d <= BType::INT4;
      d = static_cast<BType>(static_cast<int>(d) + 1)) {
    if (d == BType::UNDEFINED || d == BType::STRING || d == BType::COMPLEX64 ||
        d == BType::COMPLEX128)
      continue;
    result &= predicate(d);
  }
  return result;
}

template <typename T, T... ints>
std::vector<T> nums(std::integer_sequence<T, ints...> int_seq) {
  std::vector<T> v;
  (v.push_back(ints), ...);
  return v;
}

MLIRContext *createCtx() {
  MLIRContext *ctx = new MLIRContext();
  ctx->loadDialect<ONNXDialect>();
  return ctx;
}

template <typename T>
std::unique_ptr<llvm::MemoryBuffer> buffer(ArrayRef<T> data) {
  return llvm::MemoryBuffer::getMemBufferCopy(asStringRef(data));
}

class Test {
  MLIRContext *ctx;
  Location loc;
  OpBuilder builder;
  OnnxElementsAttrBuilder elmsBuilder;
  Type F32;
  Type F16;
  Type U32;
  Type U8;
  Type I32;
  Type I64;
  Type I8;
  Type I1;
  Type I4;
  Type U4;

public:
  Test()
      : ctx(createCtx()), loc(UnknownLoc::get(ctx)), builder(ctx),
        elmsBuilder(ctx) {
    F32 = builder.getF32Type();
    F16 = builder.getF16Type();
    U32 = builder.getIntegerType(32, /*isSigned=*/false);
    U8 = builder.getIntegerType(8, /*isSigned=*/false);
    I32 = builder.getI32Type();
    I64 = builder.getI64Type();
    I8 = builder.getI8Type();
    I1 = builder.getI1Type();
    I4 = builder.getIntegerType(4);
    U4 = builder.getIntegerType(4, /*isSigned=*/false);
  }
  ~Test() { delete ctx; }

  IntegerType getUInt(unsigned width) const {
    return IntegerType::get(ctx, width, IntegerType::Unsigned);
  }

  int test_integer_element_ranges() {
    std::cout << "test_integer_element_ranges:" << std::endl;

    ShapedType type = RankedTensorType::get({6}, I64);
    std::vector<int64_t> values{-2, 100, -5, 7, 9, -1};
    DenseElementsAttr dense = DenseElementsAttr::get(type, ArrayRef(values));
    ElementsAttr disposable =
        elmsBuilder.fromMemoryBuffer(type, buffer<int64_t>(values));

    auto checkRanges = [](ElementsAttr elements) {
      SmallVector<IntegerElementRange> ranges =
          getIntegerElementRanges(elements, 2);
      assert(ranges.size() == 2);
      assert(ranges[0].min.getSExtValue() == -5);
      assert(ranges[0].minIndex == 2);
      assert(ranges[0].max.getSExtValue() == 9);
      assert(ranges[0].maxIndex == 4);
      assert(ranges[1].min.getSExtValue() == -1);
      assert(ranges[1].minIndex == 5);
      assert(ranges[1].max.getSExtValue() == 100);
      assert(ranges[1].maxIndex == 1);

      auto violation = findIntegerRangeViolation(
          ranges[0], /*signedMin=*/-4, /*signedMax=*/8, /*isUnsigned=*/false);
      assert(violation.has_value());
      assert(violation->value.getSExtValue() == -5);
      assert(violation->index == 2);
    };
    checkRanges(dense);
    checkRanges(disposable);

    ShapedType splatType = RankedTensorType::get({8}, I32);
    int32_t value = 3;
    DenseElementsAttr denseSplat = DenseElementsAttr::get(splatType, value);
    ElementsAttr disposableSplat =
        elmsBuilder.toDisposableElementsAttr(denseSplat);
    SmallVector<IntegerElementRange> splatRanges =
        getIntegerElementRanges(disposableSplat, 4);
    assert(splatRanges.size() == 4);
    for (size_t i = 0; i < splatRanges.size(); ++i) {
      assert(splatRanges[i].min.getSExtValue() == value);
      assert(splatRanges[i].max.getSExtValue() == value);
      assert(splatRanges[i].minIndex == i);
      assert(splatRanges[i].maxIndex == i);
    }

    return 0;
  }

  int test_splat() {
    std::cout << "test_splat:" << std::endl;

    bool all = forAllBTypes([this](BType d) {
      return dispatchByBType(d, [this](auto btype) {
        using cpptype = CppType<btype>;

        Type elementType = mlirTypeOfBType(btype, ctx);
        if (elementType.getIntOrFloatBitWidth() == sizeof(cpptype) * 8) {
          ShapedType type = RankedTensorType::get({2, 1}, elementType);
          cpptype one(1);
          Attribute a = elmsBuilder.toDisposableElementsAttr(
              DenseElementsAttr::get(type, one));
          ElementsAttr e = mlir::cast<ElementsAttr>(a);
          assert(e.isSplat());
          DisposableElementsAttr i = mlir::cast<DisposableElementsAttr>(e);
          assert(i.isSplat());

          assert(eq<cpptype>(i.getSplatValue<cpptype>(), one));

          auto b = i.value_begin<cpptype>();
          assert(eq<cpptype>(*b, one));

          if (isFloatBType(btype)) {
            auto apf = i.getSplatValue<APFloat>();
            assert(near(apf.convertToDouble(), static_cast<double>(one)));
          } else {
            bool isSigned = isSignedIntBType(btype);
            auto api = i.getSplatValue<APInt>();
            auto x =
                WideNum::fromAPInt(api, isSigned).template to<cpptype>(btype);
            assert(eq<cpptype>(x, one));
          }

          auto d = i.toDenseElementsAttr();
          assert(eq<cpptype>(d.getSplatValue<cpptype>(), one));

          return true;
        } else if (!isFloatBType(btype)) {
          ShapedType type = RankedTensorType::get({2, 1}, elementType);
          APInt one(
              elementType.getIntOrFloatBitWidth(), 1, isSignedIntBType(btype));
          Attribute a = elmsBuilder.toDisposableElementsAttr(
              DenseElementsAttr::get(type, one));
          ElementsAttr e = mlir::cast<ElementsAttr>(a);
          assert(e.isSplat());
          DisposableElementsAttr i = mlir::cast<DisposableElementsAttr>(e);
          assert(i.isSplat());

          assert(eq<APInt>(i.getSplatValue<APInt>(), one));

          auto b = i.value_begin<APInt>();
          assert(eq<APInt>(*b, one));

          bool isSigned = isSignedIntBType(btype);
          auto api = i.getSplatValue<APInt>();
          auto x = WideNum::fromAPInt(api, isSigned).toAPInt(btype);
          assert(eq<APInt>(x, one));

          auto d = i.toDenseElementsAttr();
          assert(eq<APInt>(d.getSplatValue<APInt>(), one));

          return true;
        }
        llvm_unreachable("BType size should match CppType size or be an int. "
                         "If not, this test needs to be updated.");
      });
    });
    assert(all);

    return 0;
  }

  int test_transpose() {
    std::cout << "test_transpose:" << std::endl;

    ShapedType type = RankedTensorType::get({2, 3, 5}, getUInt(8));
    auto elms = nums<uint8_t>(std::make_integer_sequence<uint8_t, 30>{});
    auto e = elmsBuilder.fromMemoryBuffer(type, buffer<uint8_t>(elms));
    assert(e.getValues<uint8_t>()[0] == 0);
    assert(e.getValues<uint8_t>()[1] == 1);
    assert(e.getValues<uint8_t>()[28] == 28);
    assert(e.getValues<uint8_t>()[29] == 29);

    auto t = elmsBuilder.transpose(e, {1, 2, 0});
    assert(t.getValues<uint8_t>()[0] == 0);
    assert(t.getValues<uint8_t>()[1] == 15);
    assert(t.getValues<uint8_t>()[28] == 14);
    assert(t.getValues<uint8_t>()[29] == 29);

    return 0;
  }

  int test_unpack_int4_nibbles() {
    std::cout << "test_unpack_int4_nibbles:" << std::endl;

    // Any start and count, around the 16-byte steps of the SSE2 loop.
    std::vector<uint8_t> packed(80);
    for (size_t i = 0; i < packed.size(); ++i)
      packed[i] = static_cast<uint8_t>(i * 37 + 11);
    for (size_t first = 0; first < 4; ++first) {
      for (size_t count : {0, 1, 2, 3, 15, 16, 17, 31, 32, 33, 34, 63, 100}) {
        std::vector<char> got(count + 1, 0x55);
        unpackInt4Nibbles(reinterpret_cast<const char *>(packed.data()), first,
            count, got.data());
        for (size_t i = 0; i < count; ++i) {
          size_t pos = first + i;
          char expected =
              static_cast<char>((pos % 2 == 0) ? (packed[pos / 2] & 0x0F)
                                               : (packed[pos / 2] >> 4));
          assert(got[i] == expected);
        }
        // Nothing is written past the count.
        assert(got[count] == 0x55);
      }
    }

    // A 2-D slice whose rows are contiguous in the packed buffer, starting at
    // an odd element, gives the elements of the original.
    {
      const int64_t rows = 7, cols = 45;
      std::vector<uint8_t> bytes((rows * cols + 1) / 2);
      for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<uint8_t>(i * 91 + 5);
      ShapedType type = RankedTensorType::get({rows, cols}, U4);
      ElementsAttr e = elmsBuilder.fromPackedInt4MemoryBuffer(
          type, BType::PACKED_UINT4, buffer<uint8_t>(bytes));
      auto sliced = elmsBuilder.slice(e, {3, 37}, {2, 3}, {1, 1});
      auto orig = mlir::cast<DisposableElementsAttr>(e).getValues<uint_4>();
      auto sv = mlir::cast<DisposableElementsAttr>(sliced).getValues<uint_4>();
      for (int64_t r = 0; r < 3; ++r)
        for (int64_t c = 0; c < 37; ++c)
          assert(eq<uint_4>(sv[r * 37 + c], orig[(r + 2) * cols + c + 3]));
    }

    return 0;
  }

  int test_pack_int4_nibbles() {
    std::cout << "test_pack_int4_nibbles:" << std::endl;

    // Packing undoes unpacking for any count, around the 32-element steps of
    // the SSE2 loop, and ignores the high nibble of each source byte. The
    // values are pseudo-random, so no two SIMD blocks hold the same data and
    // an index error shows.
    std::vector<char> values(100);
    std::mt19937 random(42);
    for (char &value : values)
      value = static_cast<char>(random());
    for (size_t count : {0, 1, 2, 3, 31, 32, 33, 35, 64, 99}) {
      const size_t numBytes = (count + 1) / 2;
      std::vector<char> packed(numBytes + 1, 0x55);
      packInt4Nibbles(values.data(), count, packed.data());
      // Nothing is written past the packed bytes.
      assert(packed[numBytes] == 0x55);
      std::vector<char> unpacked(count);
      unpackInt4Nibbles(packed.data(), 0, count, unpacked.data());
      for (size_t i = 0; i < count; ++i)
        assert(unpacked[i] == (values[i] & 0x0F));
      // An odd last value leaves the high nibble zero.
      if (count % 2)
        assert((static_cast<uint8_t>(packed[numBytes - 1]) >> 4) == 0);
    }

    // A lazy constant gives its elements packed, from its buffer when that
    // holds them so and otherwise from a copy.
    // Packed bytes of [1, -2, 3, -8, 7, 0] (int4) / [1, 14, 3, 8, 7, 0]
    // (uint4).
    const std::vector<uint8_t> bytes = {0xE1, 0x83, 0x07};
    auto packedOf = [](DisposableElementsAttr attr) {
      ArrayBuffer<char> packed = attr.getPackedNibbleBytes();
      return std::vector<uint8_t>(packed.get().begin(), packed.get().end());
    };
    auto disposable = [](ElementsAttr attr) {
      return mlir::cast<DisposableElementsAttr>(attr);
    };
    for (auto [type, bufferBType] : {std::pair(I4, BType::PACKED_INT4),
             std::pair(U4, BType::PACKED_UINT4)}) {
      // Contiguous: the buffer itself, not a copy.
      std::unique_ptr<llvm::MemoryBuffer> membuf = buffer<uint8_t>(bytes);
      const char *bufferStart = membuf->getBufferStart();
      auto attr = disposable(elmsBuilder.fromPackedInt4MemoryBuffer(
          RankedTensorType::get({6}, type), bufferBType, std::move(membuf)));
      ArrayBuffer<char> packed = attr.getPackedNibbleBytes();
      assert(packed.get().data() == bufferStart);
      assert(packed.get().size() == 3);
      assert(packedOf(attr) == bytes);

      // An odd count with a nonzero high nibble past the last element.
      auto odd = disposable(elmsBuilder.fromPackedInt4MemoryBuffer(
          RankedTensorType::get({5}, type), bufferBType,
          buffer<uint8_t>({0xE1, 0x83, 0xF7})));
      assert(packedOf(odd) == std::vector<uint8_t>({0xE1, 0x83, 0x07}));

      // Transposed: [[1, -2, 3], [-8, 7, 0]] -> [[1, -8], [-2, 7], [3, 0]].
      auto transposed = disposable(
          elmsBuilder.transpose(elmsBuilder.reshape(attr, {2, 3}), {1, 0}));
      assert(packedOf(transposed) == std::vector<uint8_t>({0x81, 0x7E, 0x03}));

      // A slice starting at an odd element: [-2, 3, -8].
      auto sliced = disposable(elmsBuilder.slice(attr, {3}, {1}, {1}));
      assert(packedOf(sliced) == std::vector<uint8_t>({0x3E, 0x08}));

      // Broadcast: [[1, -2]] -> [[1, -2], [1, -2], [1, -2]].
      auto row = disposable(elmsBuilder.fromPackedInt4MemoryBuffer(
          RankedTensorType::get({1, 2}, type), bufferBType,
          buffer<uint8_t>({0xE1})));
      auto broadcast = disposable(elmsBuilder.expand(row, {3, 2}));
      assert(packedOf(broadcast) == std::vector<uint8_t>({0xE1, 0xE1, 0xE1}));

      // With a transformer: each element plus one, wrapping in 4 bits:
      // [2, -1, 4, -7, -8, 1] (int4) / [2, 15, 4, 9, 8, 1] (uint4).
      auto incremented = disposable(
          elmsBuilder.transform(attr, type, [bufferBType](WideNum n) {
            WideNum result;
            if (bufferBType == BType::PACKED_INT4)
              result.i64 = n.i64 == 7 ? -8 : n.i64 + 1;
            else
              result.u64 = (n.u64 + 1) & 0x0F;
            return result;
          }));
      assert(packedOf(incremented) == std::vector<uint8_t>({0xF2, 0x94, 0x18}));
    }

    return 0;
  }

  int test_slice() {
    std::cout << "test_slice:" << std::endl;

    ShapedType type = RankedTensorType::get({2, 3}, getUInt(8));
    auto elms = nums<uint8_t>(std::make_integer_sequence<uint8_t, 6>{});
    auto e = elmsBuilder.fromMemoryBuffer(type, buffer<uint8_t>(elms));

    auto s = elmsBuilder.slice(e, {2, 2}, {0, 1}, {1, 1});
    assert(s.getValues<uint8_t>()[0] == 1);
    assert(s.getValues<uint8_t>()[1] == 2);
    assert(s.getValues<uint8_t>()[2] == 4);
    assert(s.getValues<uint8_t>()[3] == 5);

    // An empty slice is valid even if its combined start offset (2 * 3 + 1)
    // lies beyond the six elements of the buffer.
    auto empty = elmsBuilder.slice(e, {0, 2}, {2, 1}, {1, 1});
    assert(empty.getNumElements() == 0);

    // A transformed constant is sliced on its buffer and keeps the transformer.
    // e = [[0, 1, 2], [3, 4, 5]], so f = e * 0.5 + 1 as f32.
    ElementsAttr f = elmsBuilder.transform(e, F32, [](WideNum n) {
      return WideNum::widen<BType::DOUBLE>(
          static_cast<double>(n.narrow<BType::UINT64>()) * 0.5 + 1);
    });
    {
      auto sf = elmsBuilder.slice(f, {2, 2}, {0, 1}, {1, 1});
      assert(sf.getElementType() == F32);
      std::vector<float> expected = {1.5, 2, 3, 3.5};
      for (size_t i = 0; i < 4; ++i)
        assert(sf.getValues<float>()[i] == expected[i]);
      assert(
          elmsBuilder.slice(f, {0, 2}, {2, 1}, {1, 1}).getNumElements() == 0);
    }

    // A transformed view with strides: transpose to [[0, 3], [1, 4], [2, 5]]
    // and take rows 0 and 2.
    {
      auto t = elmsBuilder.transpose(f, {1, 0});
      auto st = elmsBuilder.slice(t, {2, 2}, {0, 0}, {2, 1});
      std::vector<float> expected = {1, 2.5, 2, 3.5};
      for (size_t i = 0; i < 4; ++i)
        assert(st.getValues<float>()[i] == expected[i]);
    }

    // A cast without a transformer (ui8 to ui16 share a wide type).
    {
      auto c = elmsBuilder.castToIntElementType(e, getUInt(16));
      auto sc = elmsBuilder.slice(c, {1, 3}, {1, 0}, {1, 1});
      assert(sc.getElementType() == getUInt(16));
      for (size_t i = 0; i < 3; ++i)
        assert(
            mlir::cast<DisposableElementsAttr>(sc).getValues<uint16_t>()[i] ==
            3 + i);
    }

    // Split slices each part: f = [[1, 1.5, 2], [2.5, 3, 3.5]] along axis 1.
    {
      auto parts = elmsBuilder.split(f, 1, {1, 2});
      assert(parts.size() == 2);
      assert(parts[0].getShapedType().getShape() == ArrayRef<int64_t>({2, 1}));
      assert(parts[0].getValues<float>()[0] == 1);
      assert(parts[0].getValues<float>()[1] == 2.5);
      std::vector<float> expected = {1.5, 2, 3, 3.5};
      for (size_t i = 0; i < 4; ++i)
        assert(parts[1].getValues<float>()[i] == expected[i]);
    }

    // A transformed packed int4 buffer: [1, -2, 3, -8, 7, 0] as f32.
    {
      ElementsAttr packed =
          elmsBuilder.fromPackedInt4MemoryBuffer(RankedTensorType::get({6}, I4),
              BType::PACKED_INT4, buffer<uint8_t>({0xE1, 0x83, 0x07}));
      ElementsAttr pf =
          elmsBuilder.castToFPElementType(packed, mlir::cast<FloatType>(F32));
      auto sp = elmsBuilder.slice(pf, {3}, {1}, {2});
      std::vector<float> expected = {-2, -8, 0};
      for (size_t i = 0; i < 3; ++i)
        assert(sp.getValues<float>()[i] == expected[i]);
    }

    return 0;
  }

  // A DisposableElementsAttr can be backed by packed int4/uint4 bytes (two
  // values per byte, as in ONNX's packed data) and unpack them on read.
  int test_packed_int4() {
    std::cout << "test_packed_int4:" << std::endl;

    // byte0=0xE1: nibble0=0x1=1,        nibble1=0xE=-2 (int4) / 14 (uint4)
    // byte1=0x83: nibble0=0x3=3,        nibble1=0x8=-8 (int4) /  8 (uint4)
    // byte2=0x07: nibble0=0x7=7,        nibble1=0x0=0
    std::vector<uint8_t> packedBytes = {0xE1, 0x83, 0x07};
    std::vector<int_4> expectedI4 = {
        int_4(1), int_4(-2), int_4(3), int_4(-8), int_4(7), int_4(0)};
    std::vector<uint_4> expectedU4 = {
        uint_4(1), uint_4(14), uint_4(3), uint_4(8), uint_4(7), uint_4(0)};

    ShapedType typeI4 = RankedTensorType::get({6}, I4);
    ShapedType typeU4 = RankedTensorType::get({6}, U4);

    ElementsAttr packedI4 = elmsBuilder.fromPackedInt4MemoryBuffer(
        typeI4, BType::PACKED_INT4, buffer<uint8_t>(packedBytes));
    ElementsAttr packedU4 = elmsBuilder.fromPackedInt4MemoryBuffer(
        typeU4, BType::PACKED_UINT4, buffer<uint8_t>(packedBytes));

    // getArray<X>() unpacks correctly.
    {
      auto arr = mlir::cast<DisposableElementsAttr>(packedI4).getArray<int_4>();
      for (size_t i = 0; i < 6; ++i)
        assert(eq<int_4>(arr.get()[i], expectedI4[i]));
      auto arrU =
          mlir::cast<DisposableElementsAttr>(packedU4).getArray<uint_4>();
      for (size_t i = 0; i < 6; ++i)
        assert(eq<uint_4>(arrU.get()[i], expectedU4[i]));
    }

    // Iteration (value_begin / getValues) unpacks correctly.
    {
      auto b =
          mlir::cast<DisposableElementsAttr>(packedI4).value_begin<int_4>();
      for (size_t i = 0; i < 6; ++i, ++b)
        assert(eq<int_4>(*b, expectedI4[i]));
    }

    // toDenseElementsAttr() unpacks correctly.
    {
      // Dense's generic getValues<T>() requires sizeof(T)*8 to match the
      // element type's declared bit width exactly, which int_4 (a 1-byte
      // wrapper for a 4-bit value) doesn't -- iterate as APInt instead, like
      // the existing test_splat() does for non-byte-aligned int types.
      DenseElementsAttr dense =
          mlir::cast<DisposableElementsAttr>(packedI4).toDenseElementsAttr();
      size_t i = 0;
      for (const APInt &v : dense.getValues<APInt>())
        assert(v.getSExtValue() == static_cast<int64_t>(expectedI4[i++]));
      assert(i == 6);
    }

    // Bit-for-bit cross-check against the eager fromArray path, built from the
    // already-unpacked equivalent.
    {
      ElementsAttr eagerI4 = elmsBuilder.fromArray<int_4>(
          typeI4, [&expectedI4](MutableArrayRef<int_4> dst) {
            for (size_t i = 0; i < 6; ++i)
              dst[i] = expectedI4[i];
          });
      assert(ElementsAttrBuilder::equal(packedI4, eagerI4));

      ElementsAttr eagerU4 = elmsBuilder.fromArray<uint_4>(
          typeU4, [&expectedU4](MutableArrayRef<uint_4> dst) {
            for (size_t i = 0; i < 6; ++i)
              dst[i] = expectedU4[i];
          });
      assert(ElementsAttrBuilder::equal(packedU4, eagerU4));
    }

    // Non-contiguous access (reshape [6] -> [2,3] -> transpose -> [3,2])
    // exercises atFlatIndex/flatIndexToBufferPos's packed branch outside the
    // pure contiguous fast path.
    {
      auto reshaped = elmsBuilder.reshape(packedI4, {2, 3});
      auto transposed = elmsBuilder.transpose(reshaped, {1, 0});
      // transposed[i][j] == reshaped[j][i] == packedI4[j*3 + i]
      std::vector<int_4> expectedTransposed = {
          int_4(1), int_4(-8), int_4(-2), int_4(7), int_4(3), int_4(0)};
      auto tv =
          mlir::cast<DisposableElementsAttr>(transposed).getValues<int_4>();
      for (size_t i = 0; i < 6; ++i)
        assert(eq<int_4>(tv[i], expectedTransposed[i]));
      // The raw bytes of the view hold one nibble per byte, in view order.
      auto transposedAttr = mlir::cast<DisposableElementsAttr>(transposed);
      ArrayBuffer<char> transposedBytes = transposedAttr.getRawBytes();
      std::vector<char> expectedBytes = {0x1, 0x8, 0xE, 0x7, 0x3, 0x0};
      assert(transposedBytes.get().size() == 6);
      for (size_t i = 0; i < 6; ++i)
        assert(transposedBytes.get()[i] == expectedBytes[i]);
    }

    // Slicing a packed buffer, contiguously and with a stride.
    {
      auto sliced = elmsBuilder.slice(packedI4, {4}, {1}, {1});
      std::vector<int_4> expectedSlice = {
          int_4(-2), int_4(3), int_4(-8), int_4(7)};
      auto sv = mlir::cast<DisposableElementsAttr>(sliced).getValues<int_4>();
      for (size_t i = 0; i < 4; ++i)
        assert(eq<int_4>(sv[i], expectedSlice[i]));

      auto strided = elmsBuilder.slice(packedI4, {3}, {0}, {2});
      std::vector<int_4> expectedStrided = {int_4(1), int_4(3), int_4(7)};
      auto tv2 = mlir::cast<DisposableElementsAttr>(strided).getValues<int_4>();
      for (size_t i = 0; i < 3; ++i)
        assert(eq<int_4>(tv2[i], expectedStrided[i]));
    }

    // Slicing a transposed view reads the nibbles in place, with an offset
    // and strides, and gives the same values as slicing the dense equivalent.
    {
      auto reshaped = elmsBuilder.reshape(packedI4, {2, 3});
      auto transposed = elmsBuilder.transpose(reshaped, {1, 0}); // shape [3,2]
      // transposed = [[1,-8],[-2,7],[3,0]]; take rows 1.. and column 1.
      auto sliced = elmsBuilder.slice(transposed, {2, 1}, {1, 1}, {1, 1});
      auto sv = mlir::cast<DisposableElementsAttr>(sliced).getValues<int_4>();
      assert(eq<int_4>(sv[0], int_4(7)));
      assert(eq<int_4>(sv[1], int_4(0)));
      // An empty slice is fine too.
      auto empty = elmsBuilder.slice(transposed, {0, 2}, {3, 0}, {1, 1});
      assert(empty.getNumElements() == 0);
    }

    // A broadcast addresses the buffer through zero strides, so the view has
    // more elements than the one-byte buffer holds.
    {
      ShapedType type2 = RankedTensorType::get({2}, I4);
      ElementsAttr packed2 = elmsBuilder.fromPackedInt4MemoryBuffer(
          type2, BType::PACKED_INT4, buffer<uint8_t>({0xE1}));
      auto expanded = mlir::cast<DisposableElementsAttr>(
          elmsBuilder.expand(packed2, {3, 2}));
      ArrayBuffer<WideNum> wideNums = expanded.getWideNums();
      assert(wideNums.get().size() == 6);
      for (size_t i = 0; i < 6; ++i)
        assert(wideNums.get()[i].i64 == (i % 2 == 0 ? 1 : -2));
      ArrayBuffer<char> rawBytes = expanded.getRawBytes();
      assert(rawBytes.get().size() == 6);
      for (size_t i = 0; i < 6; ++i)
        assert(rawBytes.get()[i] == (i % 2 == 0 ? 0x1 : 0xE));
    }

    // Widening casts must read the packed buffer through its own type and give
    // sign-extended (int4) or zero-extended (uint4) values in the new type.
    {
      for (Type wide : {I8, I32, I64}) {
        auto castI4 = mlir::cast<DisposableElementsAttr>(
            elmsBuilder.castElementType(packedI4, wide));
        ElementsAttr denseI4 = castI4.toDenseElementsAttr();
        size_t i = 0;
        for (const APInt &v : denseI4.getValues<APInt>())
          assert(v.getSExtValue() == static_cast<int64_t>(expectedI4[i++]));
        assert(i == 6);
      }
      auto castI8 = mlir::cast<DisposableElementsAttr>(
          elmsBuilder.castElementType(packedI4, I8));
      ArrayBuffer<char> bytesI8 = castI8.getRawBytes();
      assert(bytesI8.get().size() == 6);
      for (size_t i = 0; i < 6; ++i)
        assert(static_cast<int8_t>(bytesI8.get()[i]) ==
               static_cast<int8_t>(expectedI4[i]));

      for (Type wide : {U8, U32}) {
        auto castU4 = mlir::cast<DisposableElementsAttr>(
            elmsBuilder.castElementType(packedU4, wide));
        ElementsAttr denseU4 = castU4.toDenseElementsAttr();
        size_t i = 0;
        for (const APInt &v : denseU4.getValues<APInt>())
          assert(v.getZExtValue() == static_cast<uint64_t>(expectedU4[i++]));
        assert(i == 6);
      }
    }

    return 0;
  }

  int test_scrub_packed_int4() {
    std::cout << "test_scrub_packed_int4:" << std::endl;

    // Scrubbing makes every constant dense, except packed int4/uint4 ones that
    // are large enough, when asked to preserve them.
    struct Case {
      int64_t minElements;
      bool expectPreserved;
    };
    for (Case c :
        {Case{-1, false}, Case{7, false}, Case{6, true}, Case{0, true}}) {
      ShapedType packedType = RankedTensorType::get({6}, I4);
      ElementsAttr packed = elmsBuilder.fromPackedInt4MemoryBuffer(
          packedType, BType::PACKED_INT4, buffer<uint8_t>({0xE1, 0x83, 0x07}));
      ShapedType plainType = RankedTensorType::get({2}, I8);
      ElementsAttr plain =
          elmsBuilder.fromMemoryBuffer(plainType, buffer<int8_t>({1, 2}));

      OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
      OpBuilder b(ctx);
      b.setInsertionPointToStart(module->getBody());
      auto packedOp = ONNXConstantOp::create(b, loc, Attribute(), packed);
      auto plainOp = ONNXConstantOp::create(b, loc, Attribute(), plain);

      DisposablePool::get<ONNXDialect>(ctx)->scrub(*module,
          {{ONNXConstantOp::getOperationName(), "value"}}, c.minElements);

      // Constants other than packed int4/uint4 are always dense afterwards.
      assert(isa<DenseElementsAttr>(plainOp.getValueAttr()));
      assert(isa<DisposableElementsAttr>(packedOp.getValueAttr()) ==
             c.expectPreserved);
      assert(isa<DenseElementsAttr>(packedOp.getValueAttr()) ==
             !c.expectPreserved);
      // Either way the values are still readable.
      auto values = mlir::cast<ElementsAttr>(packedOp.getValueAttr());
      std::vector<int64_t> expected = {1, -2, 3, -8, 7, 0};
      size_t i = 0;
      for (const APInt &v : values.getValues<APInt>())
        assert(v.getSExtValue() == expected[i++]);
      assert(i == 6);
    }

    return 0;
  }

  int test_scrub_preserve_predicate() {
    std::cout << "test_scrub_preserve_predicate:" << std::endl;

    // The predicate decides per op, for any element type.
    {
      ElementsAttr small = elmsBuilder.fromMemoryBuffer(
          RankedTensorType::get({2}, I8), buffer<int8_t>({1, 2}));
      ElementsAttr large = elmsBuilder.fromMemoryBuffer(
          RankedTensorType::get({4}, I32), buffer<int32_t>({1, 2, 3, 4}));

      OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
      OpBuilder b(ctx);
      b.setInsertionPointToStart(module->getBody());
      auto smallOp = ONNXConstantOp::create(b, loc, Attribute(), small);
      auto largeOp = ONNXConstantOp::create(b, loc, Attribute(), large);

      DisposablePool::get<ONNXDialect>(ctx)->scrub(*module,
          {{ONNXConstantOp::getOperationName(), "value"}}, /*packedMin=*/-1,
          [](Operation *, DisposableElementsAttr attr) {
            return attr.getNumElements() >= 4;
          });

      assert(isa<DenseElementsAttr>(smallOp.getValueAttr()));
      assert(isa<DisposableElementsAttr>(largeOp.getValueAttr()));
      auto values = mlir::cast<ElementsAttr>(largeOp.getValueAttr());
      int64_t expected = 1;
      for (const APInt &v : values.getValues<APInt>())
        assert(v.getSExtValue() == expected++);
    }

    // An attribute shared by two ops is kept by both if either keeps it, so
    // that converting it for one of them does not dispose the buffer of the
    // other.
    {
      ElementsAttr shared = elmsBuilder.fromMemoryBuffer(
          RankedTensorType::get({3}, I32), buffer<int32_t>({7, 8, 9}));

      OwningOpRef<ModuleOp> module(ModuleOp::create(loc));
      OpBuilder b(ctx);
      b.setInsertionPointToStart(module->getBody());
      auto first = ONNXConstantOp::create(b, loc, Attribute(), shared);
      auto second = ONNXConstantOp::create(b, loc, Attribute(), shared);

      Operation *firstOp = first.getOperation();
      DisposablePool::get<ONNXDialect>(ctx)->scrub(*module,
          {{ONNXConstantOp::getOperationName(), "value"}}, /*packedMin=*/-1,
          [firstOp](
              Operation *op, DisposableElementsAttr) { return op == firstOp; });

      assert(isa<DisposableElementsAttr>(first.getValueAttr()));
      assert(isa<DisposableElementsAttr>(second.getValueAttr()));
      auto values = mlir::cast<ElementsAttr>(second.getValueAttr());
      int64_t expected = 7;
      for (const APInt &v : values.getValues<APInt>())
        assert(v.getSExtValue() == expected++);
    }

    return 0;
  }

  int test_cast() {
    std::cout << "test_cast:" << std::endl;

    ShapedType type = RankedTensorType::get({1}, I64);
    auto e = elmsBuilder.fromMemoryBuffer(type, buffer<int64_t>({256}));
    auto c = elmsBuilder.castElementType(e, F32);
    assert(c.getSplatValue<float>() == 256.0);

    return 0;
  }

  int test_equal_ints() {
    std::cout << "test_equal_ints:" << std::endl;

    ShapedType type2xi64 = RankedTensorType::get({2}, I64);
    auto e2s_i64 =
        elmsBuilder.fromMemoryBuffer(type2xi64, buffer<int64_t>({-2, 2}));
    auto e3s_i64 =
        elmsBuilder.fromMemoryBuffer(type2xi64, buffer<int64_t>({-3, 3}));

    assert(ElementsAttrBuilder::equal(e2s_i64, e2s_i64));
    assert(!ElementsAttrBuilder::equal(e3s_i64, e2s_i64));

    ShapedType type2xu8 = RankedTensorType::get({2}, U8);
    auto e2s_u8 =
        elmsBuilder.fromMemoryBuffer(type2xu8, buffer<uint8_t>({0xfe, 2}));
    auto e2s_i64_u8 = elmsBuilder.castElementType(e2s_i64, U8);
    auto e3s_i64_u8 = elmsBuilder.castElementType(e3s_i64, U8);

    assert(!ElementsAttrBuilder::equal(e3s_i64_u8, e2s_u8));
    assert(ElementsAttrBuilder::equal(e2s_i64_u8, e2s_u8));

    uint8_t u8_0xfe = 0xfe, u8_2 = 2;
    auto d2s_u8 = DenseElementsAttr::get(type2xu8, {u8_0xfe, u8_2});

    assert(ElementsAttrBuilder::equal(d2s_u8, e2s_u8));
    assert(ElementsAttrBuilder::equal(d2s_u8, e2s_i64_u8));
    assert(!ElementsAttrBuilder::equal(d2s_u8, e3s_i64_u8));

    return 0;
  }

  int test_equal_fps() {
    std::cout << "test_equal_fps:" << std::endl;

    ShapedType type2xf32 = RankedTensorType::get({2}, F32);
    float zero = 0.0f;
    auto d0s_f32_splat = DenseElementsAttr::get(type2xf32, {zero});
    auto d0s_f32 = DenseElementsAttr::get(type2xf32, {zero, -zero});

    assert(d0s_f32_splat != d0s_f32);
    assert(ElementsAttrBuilder::equal(d0s_f32_splat, d0s_f32));

    float nan = std::nanf("");
    assert(std::isnan(nan));
    auto dnans = DenseElementsAttr::get(type2xf32, {nan});

    // float NaN != NaN and the same goes for ElementsAttr::equal
    assert(nan != nan);
    assert(!ElementsAttrBuilder::equal(dnans, dnans));

    // one+delta can be expressed with f32 precision but not f16
    float one = 1.0f, delta = 0.00001f;

    ShapedType type1xf32 = RankedTensorType::get({1}, F32);
    auto d_one_f32 = DenseElementsAttr::get(type1xf32, {one});
    auto d_oneplus_f32 = DenseElementsAttr::get(type1xf32, {one + delta});
    assert(!ElementsAttrBuilder::equal(d_one_f32, d_oneplus_f32));

    auto d_one_f16 = elmsBuilder.castElementType(d_one_f32, F16);
    auto d_oneplus_f16 = elmsBuilder.castElementType(d_oneplus_f32, F16);
    assert(ElementsAttrBuilder::equal(d_one_f16, d_oneplus_f16));

    return 0;
  }

  int test_small_types() {
    for (BType bt : {BType::INT2, BType::UINT2, BType::FLOAT4E2M1,
             BType::FLOAT6E2M3, BType::FLOAT6E3M2, BType::FLOAT8E8M0}) {
      std::cout << "test_small_type: " << static_cast<int>(bt) << std::endl;
      unsigned width = bitwidthOfBType(bt);
      int64_t count = 1 << width;
      auto type =
          RankedTensorType::get({2, count / 2}, mlirTypeOfBType(bt, ctx));
      SmallVector<char> raw;
      for (int64_t i = 0; i < count; ++i)
        raw.push_back(i);
      auto dense = DenseElementsAttr::getFromRawBuffer(type, raw);
      auto reshaped = elmsBuilder.reshape(dense, {count});
      auto restored = elmsBuilder.reshape(reshaped, {2, count / 2});
      assert(ElementsAttrBuilder::toDenseElementsAttr(restored) == dense);
      auto transposed = elmsBuilder.transpose(dense, {1, 0});
      auto transposedDense =
          ElementsAttrBuilder::toDenseElementsAttr(transposed);
      auto transposedBytes = transposedDense.getRawData();
      for (int64_t i = 0; i < count / 2; ++i) {
        assert(static_cast<uint8_t>(transposedBytes[2 * i]) == i);
        assert(
            static_cast<uint8_t>(transposedBytes[2 * i + 1]) == i + count / 2);
      }
      Type wideType;
      if (isFloatBType(bt))
        wideType = builder.getF64Type();
      else
        wideType = builder.getIntegerType(64, !isUnsignedIntBType(bt));
      auto wide = elmsBuilder.castElementType(dense, wideType);
      auto narrowed = elmsBuilder.castElementType(wide, type.getElementType());
      auto result = ElementsAttrBuilder::toDenseElementsAttr(narrowed);
      assert(result.getRawData() == dense.getRawData());

      if (auto floatType = dyn_cast<FloatType>(type.getElementType())) {
        auto saturated = elmsBuilder.castToFPElementType(wide, floatType, true);
        auto satDense = ElementsAttrBuilder::toDenseElementsAttr(saturated);
        assert(satDense.getRawData() == dense.getRawData());
      }

      // Exercise narrowing after arithmetic, including integer wrapping and
      // rounding or overflow in the floating-point result format.
      WideNum (*add)(WideNum, WideNum);
      if (isFloatBType(bt))
        add = [](WideNum a, WideNum b) {
          return WideNum::from(BType::DOUBLE, a.dbl + b.dbl);
        };
      else if (isUnsignedIntBType(bt))
        add = [](WideNum a, WideNum b) {
          return WideNum::from(BType::UINT64, a.u64 + b.u64);
        };
      else
        add = [](WideNum a, WideNum b) {
          return WideNum::from(BType::INT64, a.i64 + b.i64);
        };
      auto sum = ElementsAttrBuilder::toDenseElementsAttr(
          elmsBuilder.combine(dense, dense, type, add));
      if (isFloatBType(bt)) {
        for (int64_t i = 0; i < count; ++i) {
          auto expected = dense.getValues<llvm::APFloat>()[i];
          // Preserve NaN explicitly: the source format may have no payload.
          if (expected.isNaN())
            expected = llvm::APFloat::getQNaN(llvm::APFloat::IEEEdouble());
          bool losesInfo;
          expected.convert(llvm::APFloat::IEEEdouble(),
              llvm::APFloat::rmNearestTiesToEven, &losesInfo);
          auto rhs = expected;
          expected.add(rhs, llvm::APFloat::rmNearestTiesToEven);
          expected.convert(
              cast<FloatType>(type.getElementType()).getFloatSemantics(),
              llvm::APFloat::rmNearestTiesToEven, &losesInfo);
          assert(sum.getValues<llvm::APFloat>()[i].bitcastToAPInt() ==
                 expected.bitcastToAPInt());
        }
      } else {
        for (int64_t i = 0; i < count; ++i)
          assert(sum.getValues<llvm::APInt>()[i].getZExtValue() ==
                 static_cast<uint64_t>((2 * i) & (count - 1)));
      }

      // Splat reads, expansion and materialization use separate code paths.
      auto splatType = RankedTensorType::get({1}, type.getElementType());
      auto splat = DenseElementsAttr::getFromRawBuffer(
          splatType, ArrayRef<char>(raw).slice(1, 1));
      auto expanded = elmsBuilder.expand(splat, {5});
      auto expandedDense = ElementsAttrBuilder::toDenseElementsAttr(expanded);
      assert(expandedDense.isSplat());
      assert(expandedDense.getRawData()[0] == 1);
      assert(ElementsAttrBuilder::allEqual(
          expandedDense, getElementsSplatWideNum(splat)));
    }
    return 0;
  }

  int test_equal_bools() {
    std::cout << "test_equal_bools:" << std::endl;

    ShapedType type2xu32 = RankedTensorType::get({2}, U32);
    uint32_t u32_0 = 0, u32_2 = 2;
    auto d0_2_u32 = DenseElementsAttr::get(type2xu32, {u32_0, u32_2});
    auto e0_2_i1 = elmsBuilder.castElementType(d0_2_u32, I1);

    ShapedType type2xi1 = RankedTensorType::get({2}, I1);
    auto dF_T_i1 = DenseElementsAttr::get(type2xi1, {false, true});

    assert(e0_2_i1 != dF_T_i1);
    assert(ElementsAttrBuilder::equal(e0_2_i1, dF_T_i1));

    return 0;
  }
};

} // namespace

int main(int argc, char *argv[]) {
  Test test;
  int failures = 0;
  failures += test.test_integer_element_ranges();
  failures += test.test_splat();
  failures += test.test_transpose();
  failures += test.test_packed_int4();
  failures += test.test_scrub_packed_int4();
  failures += test.test_scrub_preserve_predicate();
  failures += test.test_unpack_int4_nibbles();
  failures += test.test_pack_int4_nibbles();
  failures += test.test_slice();
  failures += test.test_small_types();
  failures += test.test_cast();
  failures += test.test_equal_ints();
  failures += test.test_equal_fps();
  failures += test.test_equal_bools();
  if (failures != 0) {
    std::cerr << failures << " test failures\n";
    return 1;
  }
  return 0;
}
