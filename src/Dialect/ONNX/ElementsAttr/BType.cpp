/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----------------------------- BType.cpp ------------------------------===//
//
// Basic data types.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"

#include "mlir/IR/Builders.h"

using namespace mlir;

namespace onnx_mlir {

std::optional<BType> btypeOfMlirTypeIfSupported(Type type) {
  // clang-format off
  if (mlir::isa<Float4E2M1FNType>(type))   return BType::FLOAT4E2M1;
  if (mlir::isa<Float6E2M3FNType>(type))   return BType::FLOAT6E2M3;
  if (mlir::isa<Float6E3M2FNType>(type))   return BType::FLOAT6E3M2;
  if (mlir::isa<Float8E4M3FNType>(type))   return BType::FLOAT8E4M3FN;
  if (mlir::isa<Float8E4M3FNUZType>(type)) return BType::FLOAT8E4M3FNUZ;
  if (mlir::isa<Float8E5M2Type>(type))     return BType::FLOAT8E5M2;
  if (mlir::isa<Float8E5M2FNUZType>(type)) return BType::FLOAT8E5M2FNUZ;
  if (mlir::isa<Float8E8M0FNUType>(type))  return BType::FLOAT8E8M0;
  if (mlir::isa<Float16Type>(type))        return BType::FLOAT16;
  if (mlir::isa<BFloat16Type>(type))       return BType::BFLOAT16;
  if (mlir::isa<Float32Type>(type))        return BType::FLOAT;
  if (mlir::isa<Float64Type>(type))        return BType::DOUBLE;
  auto itype = mlir::dyn_cast<IntegerType>(type);
  if (!itype)
    return std::nullopt;
  switch (itype.getWidth()) {
    case  1: return BType::BOOL;
    case  2: return itype.isUnsigned() ? BType::UINT2  : BType::INT2;
    case  4: return itype.isUnsigned() ? BType::UINT4  : BType::INT4;
    case  8: return itype.isUnsigned() ? BType::UINT8  : BType::INT8;
    case 16: return itype.isUnsigned() ? BType::UINT16 : BType::INT16;
    case 32: return itype.isUnsigned() ? BType::UINT32 : BType::INT32;
    case 64: return itype.isUnsigned() ? BType::UINT64 : BType::INT64;
  }
  return std::nullopt;
  // clang-format on
}

BType btypeOfMlirType(Type type) {
  std::optional<BType> btype = btypeOfMlirTypeIfSupported(type);
  if (!btype)
    llvm_unreachable("unsupported int or float type");
  return *btype;
}

Type mlirTypeOfBType(BType btype, MLIRContext *ctx) {
  Builder b(ctx);
  // clang-format off
  switch (btype) {
    case BType::BOOL           : return b.getI1Type();
    case BType::INT2           : return b.getIntegerType(2);
    case BType::UINT2          : return b.getIntegerType(2, false);
    case BType::FLOAT4E2M1     : return b.getType<Float4E2M1FNType>();
    case BType::FLOAT6E2M3     : return b.getType<Float6E2M3FNType>();
    case BType::FLOAT6E3M2     : return b.getType<Float6E3M2FNType>();
    case BType::FLOAT8E8M0     : return b.getType<Float8E8M0FNUType>();
    case BType::INT4           : return b.getIntegerType(4);
    case BType::UINT4          : return b.getIntegerType(4, false);
    case BType::INT8           : return b.getIntegerType(8);
    case BType::UINT8          : return b.getIntegerType(8, false);
    case BType::INT16          : return b.getIntegerType(16);
    case BType::UINT16         : return b.getIntegerType(16, false);
    case BType::INT32          : return b.getIntegerType(32);
    case BType::UINT32         : return b.getIntegerType(32, false);
    case BType::INT64          : return b.getIntegerType(64);
    case BType::UINT64         : return b.getIntegerType(64, false);
    case BType::DOUBLE         : return b.getF64Type();
    case BType::FLOAT          : return b.getF32Type();
    case BType::FLOAT16        : return b.getF16Type();
    case BType::BFLOAT16       : return b.getBF16Type();
    case BType::FLOAT8E4M3FN   : return b.getType<Float8E4M3FNType>();
    case BType::FLOAT8E4M3FNUZ : return b.getType<Float8E4M3FNUZType>();
    case BType::FLOAT8E5M2     : return b.getType<Float8E5M2Type>();
    case BType::FLOAT8E5M2FNUZ : return b.getType<Float8E5M2FNUZType>();
    default: return {};
  }
  // clang-format on
}

bool isFloatBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::isFloat; });
}

bool isIntBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::isInt; });
}

bool isIntOrFloatBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::isIntOrFloat; });
}

bool isSignedIntBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::isSignedInt; });
}

bool isUnsignedIntBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::isUnsignedInt; });
}

unsigned bitwidthOfBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::bitwidth; });
}

std::optional<unsigned> storageBitwidthOfBType(BType d) {
  // clang-format off
  switch (d) {
  case BType::UINT2:
  case BType::INT2:
    return 2;
  case BType::UINT4:
  case BType::INT4:
  case BType::FLOAT4E2M1:
    return 4;
  case BType::UINT8:
  case BType::INT8:
  case BType::BOOL:
  case BType::FLOAT8E4M3FN:
  case BType::FLOAT8E4M3FNUZ:
  case BType::FLOAT8E5M2:
  case BType::FLOAT8E5M2FNUZ:
  case BType::FLOAT8E8M0:
    return 8;
  case BType::FLOAT6E2M3:
  case BType::FLOAT6E3M2:
    return 6;
  case BType::UINT16:
  case BType::INT16:
  case BType::FLOAT16:
  case BType::BFLOAT16:
    return 16;
  case BType::FLOAT:
  case BType::INT32:
  case BType::UINT32:
    return 32;
  case BType::INT64:
  case BType::DOUBLE:
  case BType::UINT64:
  case BType::COMPLEX64:
    return 64;
  case BType::COMPLEX128:
    return 128;
  case BType::UNDEFINED:
  case BType::STRING:
  case BType::PACKED_UINT4:
  case BType::PACKED_INT4:
    return std::nullopt;
  }
  // clang-format on
  return std::nullopt;
}

unsigned bytewidthOfBType(BType d) {
  return dispatchByBType(
      d, [](auto btype) { return BTypeTrait<btype>::bytewidth; });
}

BType wideBTypeOfBType(BType d) {
  return dispatchByBType(d,
      [](auto btype) { return toBType<typename BTypeTrait<btype>::widetype>; });
}

} // namespace onnx_mlir
