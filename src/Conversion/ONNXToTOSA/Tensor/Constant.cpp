/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------------- Constant.cpp - Const Op -----------------------------===//
//
// Copyright (c) 2022-2026 Advanced Micro Devices, Inc.
//
// =============================================================================
//
// This file lowers ONNX const operator to TOSA dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/TypeUtilities.h"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSACommon.hpp"

using namespace mlir;

namespace onnx_mlir {

namespace {

class ONNXConstOpLoweringToTOSA : public OpConversionPattern<ONNXConstantOp> {
public:
  using OpConversionPattern<ONNXConstantOp>::OpConversionPattern;
  using OpAdaptor = typename ONNXConstantOp::Adaptor;
  LogicalResult matchAndRewrite(ONNXConstantOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    std::optional<Attribute> valueAttr = adaptor.getValue();
    std::optional<Attribute> sparseAttr = adaptor.getSparseValue();
    // Only one of the attributes can/must be present. If
    // sparse is there, value is not present. Currently sparse doesn't seem to
    // be supported by TOSA.
    if (sparseAttr.has_value()) {
      return rewriter.notifyMatchFailure(
          op, "tosa.const does not support sparse value");
    }
    Attribute currentAttr = valueAttr.value();
    if (!mlir::isa<ElementsAttr>(currentAttr)) {
      return rewriter.notifyMatchFailure(
          op, "tosa.const does not support non-tensor types");
    }
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(
          op, "tosa.const does not support the requested type");
    }
    auto constant = mlir::tosa::ConstOp::create(rewriter, op.getLoc(),
        resultType, mlir::cast<ElementsAttr>(currentAttr));
    // Adapted consumers may already use this constant when conversion commits.
    // Keep its source identities before replacement snapshots those uses.
    if (auto names = op->getAttr("ResultNames"))
      constant->setAttr("ResultNames", names);
    rewriter.replaceOp(op, constant->getResults());
    return success();
  }
};

} // namespace

void populateLoweringONNXConstOpToTOSAPattern(ConversionTarget & /*target*/,
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  patterns.insert<ONNXConstOpLoweringToTOSA>(typeConverter, ctx);
}

} // namespace onnx_mlir
