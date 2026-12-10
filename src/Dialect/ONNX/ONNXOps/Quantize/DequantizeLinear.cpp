/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ DequantizeLinear.cpp - ONNX Operations ------------===//
//
// Copyright 2019-2022 The IBM Research Authors.
//
// =============================================================================
//
// This file provides definition of ONNX dialect DequantizeLinear operation.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/OpImplementation.h"
#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "ONNXOps"

using namespace mlir;
using namespace mlir::OpTrait::util;
using namespace onnx_mlir;

//===----------------------------------------------------------------------===//
// Support
//===----------------------------------------------------------------------===//

namespace onnx_mlir {

template <>
LogicalResult ONNXDequantizeLinearOpShapeHelper::computeShape() {
  ONNXDequantizeLinearOpAdaptor operandAdaptor(
      operands, op->getAttrDictionary());
  RankedTensorType xTy =
      mlir::dyn_cast<RankedTensorType>(operandAdaptor.getX().getType());
  DimsExpr outputDims;
  createIE->getShapeAsDims(operandAdaptor.getX(), outputDims);

  const auto scaleTy =
      mlir::cast<ShapedType>(operandAdaptor.getXScale().getType());
  ShapedType zeroTy;
  if (!isNoneValue(operandAdaptor.getXZeroPoint()))
    zeroTy = mlir::cast<ShapedType>(operandAdaptor.getXZeroPoint().getType());
  if (isBlockedLinearQuantization(
          scaleTy, operandAdaptor.getBlockSize(), zeroTy)) {
    setOutputDims(outputDims);
    return success();
  }

  // Get d.
  int64_t d = getPerAxisQuantizationParamLength(scaleTy);
  if (d == ShapedType::kDynamic &&
      !isNoneValue(operandAdaptor.getXZeroPoint())) {
    d = getPerAxisQuantizationParamLength(
        mlir::cast<ShapedType>(operandAdaptor.getXZeroPoint().getType()));
  }

  if (d != ShapedType::kDynamic) {
    int64_t r = xTy.getRank();
    int64_t a = operandAdaptor.getAxis();
    // Checked in verify:
    assert(-r <= a && a < r && "axis out of range");
    if (a < 0)
      a += r;
    if (!outputDims[a].isLiteral()) {
      outputDims[a] = LitIE(d);
    }
    LLVM_DEBUG(llvm::dbgs() << "literal: " << outputDims[a].getLiteral()
                            << " d = " << d << "\n");
    // Checked in verify.
    assert(outputDims[a].getLiteral() == d &&
           "x_scale and x_zero_point 1-D tensor length must match the input "
           "axis dim size");
  }

  // Get values.
  // Save the final result.
  setOutputDims(outputDims);
  return success();
}

} // namespace onnx_mlir

void ONNXDequantizeLinearOp::print(OpAsmPrinter &printer) {
  printLinearQuantizationOp(getOperation(), printer);
}

ParseResult ONNXDequantizeLinearOp::parse(
    OpAsmParser &parser, OperationState &result) {
  return parser.parseGenericOperationAfterOpName(result);
}

//===----------------------------------------------------------------------===//
// Verify
//===----------------------------------------------------------------------===//

static Type inferElementType(ONNXDequantizeLinearOp op) {
  using DType = onnx::TensorProto;
  int64_t outputDtype = op.getOutputDtype();
  if (outputDtype == DType::UNDEFINED) {
    Type scaleType = getElementTypeOrSelf(op.getXScale());
    if (isa<Float8E8M0FNUType>(scaleType))
      return {};
    return scaleType;
  }
  return mlirTypeOfBType(btypeOfOnnxDataType(outputDtype), op.getContext());
}

LogicalResult ONNXDequantizeLinearOp::verify() {
  if (failed(verifyLinearQuantizationParameterShapes(getOperation(), getX(),
          getXScale(), getXZeroPoint(), getAxis(), getBlockSize())))
    return failure();

  if (getOutputDtype() == onnx::TensorProto::UNDEFINED &&
      isa<Float8E8M0FNUType>(getElementTypeOrSelf(getXScale())))
    return emitOpError("E8M0 scales require an explicit output_dtype");
  if (failed(verifyLinearQuantizationResultElementType(getOperation(),
          inferElementType(*this), getOutputDtype(),
          "y must have the same element type as x_scale when output_dtype is "
          "omitted")))
    return failure();

  Value zero = getXZeroPoint();
  if (!isNoneValue(zero)) {
    Type inputType = getElementTypeOrSelf(getX());
    Type zeroType = getElementTypeOrSelf(zero);
    // Some imported models use signless i8 for x and ui8 for x_zero_point.
    if (inputType != zeroType && !isa<quant::QuantizedType>(inputType) &&
        !(inputType.isInteger(8) && zeroType.isInteger(8)))
      return emitOpError("x_zero_point must have the same element type as x");

    if (getElementType(zero.getType()).isInteger(32)) {
      if (auto values = getElementAttributeFromONNXValue(zero)) {
        WideNum zero = WideNum::widen<BType::INT32>(0);
        if (!ElementsAttrBuilder::allEqual(values, zero))
          return emitOpError("x_zero_point must be 0 for data type int32");
      }
    }
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Shape Inference
//===----------------------------------------------------------------------===//

std::vector<Type> ONNXDequantizeLinearOp::resultTypeInference() {
  Type elementType = inferElementType(*this);
  return {elementType ? Type(UnrankedTensorType::get(elementType))
                      : Type(NoneType::get(getContext()))};
}

LogicalResult ONNXDequantizeLinearOp::inferShapes(
    std::function<void(Region &)> doShapeInference) {
  Type elementType = inferElementType(*this);
  if (!elementType)
    return emitOpError("cannot infer result element type");
  if (!isa<RankedTensorType>(getX().getType()))
    return success();
  ONNXDequantizeLinearOpShapeHelper shapeHelper(getOperation(), {});
  return shapeHelper.computeShapeAndUpdateType(elementType);
}

//===----------------------------------------------------------------------===//
// Template instantiation
//===----------------------------------------------------------------------===//

namespace onnx_mlir {
template struct ONNXNonSpecificOpShapeHelper<ONNXDequantizeLinearOp>;
} // namespace onnx_mlir
