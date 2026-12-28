/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===============================-- TestBType.cpp ---=========================//
//
// Tests BType.
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ElementsAttr/WideNum.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

#include "mlir/IR/Builders.h"

#include <cmath>
#include <iostream>
#include <limits>

using namespace mlir;
using namespace onnx_mlir;

namespace {

MLIRContext *createCtx() {
  MLIRContext *ctx = new MLIRContext();
  ctx->loadDialect<ONNXDialect>();
  return ctx;
}

class Test {
  MLIRContext *ctx;
  OpBuilder builder;
  Type F32;
  Type I32;
  Type I64;

public:
  Test() : ctx(createCtx()), builder(ctx) {
    F32 = builder.getF32Type();
    I32 = builder.getI32Type();
    I64 = builder.getI64Type();
  }
  ~Test() { delete ctx; }

  IntegerType getUInt(unsigned width) const {
    return IntegerType::get(ctx, width, IntegerType::Unsigned);
  }

  int test_dispatchByBType() {
    std::cout << "test_dispatchByBType:" << std::endl;

    // All numeric element types are dispatchable; packed buffer markers are
    // storage-only and are tested separately.
    for (BType d = static_cast<BType>(0); d <= BType::FLOAT6E3M2;
        d = static_cast<BType>(static_cast<int>(d) + 1)) {
      if (d == BType::UNDEFINED || d == BType::STRING ||
          d == BType::COMPLEX64 || d == BType::COMPLEX128)
        continue;

      if (isIntOrFloatBType(d)) {
        if (isFloatBType(d)) {
          assert(!isSignedIntBType(d));
          assert(!isUnsignedIntBType(d));
        } else {
          assert(isSignedIntBType(d) ^ isUnsignedIntBType(d));
        }
      }

      auto dty = dispatchByBType(d, [d, this](auto btype) -> BType {
        assert(d == btype);

        using Q = BTypeTrait<btype>;
        assert(isFloatBType(btype) == Q::isFloat);
        assert(isIntOrFloatBType(btype) == Q::isIntOrFloat);
        assert(isSignedIntBType(btype) == Q::isSignedInt);
        assert(isUnsignedIntBType(btype) == Q::isUnsignedInt);

        using cpptype = CppType<btype>;
        assert(sizeof(cpptype) == Q::bytewidth);
        assert(d == toBType<cpptype>);
        Type t = toMlirType<cpptype>(ctx);
        assert(d == btypeOfMlirType(t));

        return btype;
      });
      assert(dty == d);

      Type t = mlirTypeOfBType(d, ctx);
      assert(d == btypeOfMlirType(t));
    }

    return 0;
  }

  int test_Int4() {
    std::cout << "test_Int4:" << std::endl;

    // Test that constexpr works for all these:
    constexpr int_4 int4z{};
    constexpr uint_4 uint4z{};
    constexpr BType dbint4 = toBType<decltype(int4z)>;
    constexpr BType dbuint4 = toBType<decltype(uint4z)>;
    assert(dbint4 == toBType<int_4>);
    assert(dbuint4 == toBType<uint_4>);
    assert((std::is_same_v<CppType<dbint4>, int_4>));
    assert((std::is_same_v<CppType<dbuint4>, uint_4>));

    constexpr WideNum n = WideNum::from(toBType<int_4>, true);
    assert(n.i64 == 1);

    constexpr WideNum nu = WideNum::from(toBType<uint_4>, true);
    assert(nu.u64 == 1);

    return 0;
  }

  int test_FloatingPoint16() {
    std::cout << "test_FloatingPoint16:" << std::endl;

    // Test that constexpr works for all these:
    constexpr float_16 f16z{};
    constexpr bfloat_16 bf16z{};
    constexpr BType df16 = toBType<decltype(f16z)>;
    constexpr BType dbf16 = toBType<decltype(bf16z)>;
    assert(df16 == toBType<float_16>);
    assert(dbf16 == toBType<bfloat_16>);
    assert((std::is_same_v<CppType<df16>, float_16>));
    assert((std::is_same_v<CppType<dbf16>, bfloat_16>));
    assert((std::is_same_v<CppType<toBType<float>>, float>));

    constexpr WideNum n = WideNum::from(toBType<float_16>, true);
    assert(n.dbl == 1.0);

    return 0;
  }

  int test_SmallTypes() {
    assert(btypeOfMlirType(IntegerType::get(ctx, 2, IntegerType::Signed)) ==
           BType::INT2);
    for (int value = -16; value <= 16; ++value) {
      unsigned encoding = static_cast<unsigned>(value) & 3;
      int expected = encoding >= 2 ? static_cast<int>(encoding) - 4 : encoding;
      assert(static_cast<int>(int_2(value)) == expected);
      assert(static_cast<unsigned>(uint_2(value)) == encoding);
      assert(WideNum::from(BType::INT2, int_2(value)).i64 == expected);
      assert(WideNum::from(BType::UINT2, uint_2(value)).u64 == encoding);
    }
    return 0;
  }

  template <typename FP>
  int test_SmallFloat(unsigned exponentBits, unsigned mantissaBits, int bias) {
    constexpr unsigned width = FP::bitwidth;
    unsigned count = 1u << width;
    for (unsigned encoding = 0; encoding < count; ++encoding) {
      FP value = FP::bitcastFromUInt(encoding);
      if constexpr (std::is_same_v<FP, float_8e8m0>) {
        if (encoding == 255) {
          assert(value.isNaN());
          assert(std::isnan(value.toFloat()));
          assert(std::isnan(WideNum::fromAPFloat(value.toAPFloat()).dbl));
          assert(std::isnan(WideNum::from(toBType<FP>, value).dbl));
          assert(FP::fromFloat(std::numeric_limits<float>::quiet_NaN())
                     .bitcastToUInt() == 255);
          continue;
        }
        assert(static_cast<double>(value) ==
               std::ldexp(1.0, static_cast<int>(encoding) - 127));
      } else {
        unsigned mantissa = encoding & ((1u << mantissaBits) - 1);
        unsigned exponent =
            (encoding >> mantissaBits) & ((1u << exponentBits) - 1);
        double magnitude =
            exponent == 0
                ? std::ldexp(
                      static_cast<double>(mantissa), 1 - bias - mantissaBits)
                : std::ldexp(1.0 + std::ldexp(static_cast<double>(mantissa),
                                       -static_cast<int>(mantissaBits)),
                      static_cast<int>(exponent) - bias);
        bool negative = encoding & (1u << (width - 1));
        double expected = negative ? -magnitude : magnitude;
        assert(static_cast<double>(value) == expected);
        assert(std::signbit(static_cast<double>(value)) == negative);
        assert(FP::fromAPFloat(llvm::APFloat(expected)).bitcastToUInt() ==
               encoding);
      }
      assert(WideNum::from(toBType<FP>, value)
                 .toAPFloat(toBType<FP>)
                 .bitcastToAPInt()
                 .getZExtValue() == encoding);
    }

    // Check both sides of rounding ties with double precision inputs. Casting
    // through float first would collapse these distinct values onto the tie.
    unsigned positiveCount = std::is_same_v<FP, float_8e8m0> ? 255 : count / 2;
    for (unsigned encoding = 0; encoding + 1 < positiveCount; ++encoding) {
      double low = static_cast<double>(FP::bitcastFromUInt(encoding));
      double high = static_cast<double>(FP::bitcastFromUInt(encoding + 1));
      double midpoint = low + (high - low) / 2;
      for (double input : {std::nextafter(midpoint, low), midpoint,
               std::nextafter(midpoint, high)}) {
        llvm::APFloat expected(input);
        bool losesInfo;
        expected.convert(
            FP::semantics(), llvm::APFloat::rmNearestTiesToEven, &losesInfo);
        assert(FP(input).bitcastToUInt() ==
               expected.bitcastToAPInt().getZExtValue());
      }
    }
    return 0;
  }

  int test_FloatingPoint6Import() {
    std::cout << "test_FloatingPoint6Import:" << std::endl;
    for (BType bt : {BType::FLOAT6E2M3, BType::FLOAT6E3M2}) {
      auto onnxType = static_cast<onnx::TensorProto_DataType>(bt);
      Type type = convertONNXTypeToMLIRType(builder, onnxType);
      assert(type && type == mlirTypeOfBType(bt, ctx));
      assert(cast<FloatType>(type).getWidth() == 6);
      assert(mlirTypeToOnnxType(type) == static_cast<int64_t>(bt));
      assert(storageBitwidthOfBType(bt) == 6);
      assert(btypeOfMlirTypeIfSupported(type) == bt);
    }
    return 0;
  }

  int test_FloatingPoint8() {
    std::cout << "test_FloatingPoint8:" << std::endl;

    // Test that constexpr works for all these:
    constexpr float_8e4m3fn f8e4m3fn{};
    constexpr float_8e4m3fnuz f8e4m3fnuz{};
    constexpr float_8e5m2 f8e5m2{};
    constexpr float_8e5m2fnuz f8e5m2fnuz{};
    constexpr BType df8e4m3fn = toBType<decltype(f8e4m3fn)>;
    constexpr BType df8e4m3fnuz = toBType<decltype(f8e4m3fnuz)>;
    constexpr BType df8e5m2 = toBType<decltype(f8e5m2)>;
    constexpr BType df8e5m2fnuz = toBType<decltype(f8e5m2fnuz)>;
    assert(df8e4m3fn == toBType<float_8e4m3fn>);
    assert(df8e4m3fnuz == toBType<float_8e4m3fnuz>);
    assert(df8e5m2 == toBType<float_8e5m2>);
    assert(df8e5m2fnuz == toBType<float_8e5m2fnuz>);
    assert((std::is_same_v<CppType<df8e4m3fn>, float_8e4m3fn>));
    assert((std::is_same_v<CppType<df8e4m3fnuz>, float_8e4m3fnuz>));
    assert((std::is_same_v<CppType<df8e5m2>, float_8e5m2>));
    assert((std::is_same_v<CppType<df8e5m2fnuz>, float_8e5m2fnuz>));

    constexpr WideNum n = WideNum::from(toBType<float_8e4m3fn>, true);
    assert(n.dbl == 1.0);

    return 0;
  }
};

} // namespace

int main(int argc, char *argv[]) {
  Test test;
  int failures = 0;
  failures += test.test_dispatchByBType();
  failures += test.test_Int4();
  failures += test.test_SmallTypes();
  failures += test.test_SmallFloat<float_4e2m1>(2, 1, 1);
  failures += test.test_SmallFloat<float_6e2m3>(2, 3, 1);
  failures += test.test_SmallFloat<float_6e3m2>(3, 2, 3);
  failures += test.test_SmallFloat<float_8e8m0>(8, 0, 127);
  failures += test.test_FloatingPoint16();
  failures += test.test_FloatingPoint8();
  failures += test.test_FloatingPoint6Import();
  if (failures != 0) {
    std::cerr << failures << " test failures\n";
    return 1;
  }
  return 0;
}
