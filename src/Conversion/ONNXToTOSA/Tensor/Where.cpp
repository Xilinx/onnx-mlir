// (c) Copyright 2022-2026 Advanced Micro Devices, Inc. All Rights Reserved.

#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/PatternMatch.h"
#include "src/Conversion/ONNXToTOSA/DialectBuilder.hpp"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSACommon.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"

using namespace mlir;

namespace onnx_mlir {
namespace {

class ONNXWhereLoweringToTOSA : public OpConversionPattern<ONNXWhereOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(ONNXWhereOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (failed(tosa::checkStaticRankBroadcast(op, rewriter)))
      return failure();

    auto loc = op.getLoc();
    Value pred = adaptor.getCondition();
    Value lhs = adaptor.getX();
    Value rhs = adaptor.getY();

    // Check types are compatible
    auto predType = dyn_cast<TensorType>(pred.getType());
    auto lhsType = dyn_cast<TensorType>(lhs.getType());
    auto rhsType = dyn_cast<TensorType>(rhs.getType());
    auto resultType = dyn_cast<TensorType>(op->getResultTypes()[0]);

    if (!predType || !lhsType || !rhsType || !resultType) {
      return rewriter.notifyMatchFailure(op, "Tosa only supports TensorTypes");
    }
    if (lhsType.getElementType() != rhsType.getElementType() ||
        lhsType.getElementType() != resultType.getElementType()) {
      return rewriter.notifyMatchFailure(op,
          "Expected element type for X, Y and output to be the same in "
          "onnx.Where");
    }

    OnnxBuilder onnxBuilder(rewriter, loc);
    llvm::SmallVector<Value, 4> newValues =
        tosa::equalizeRanks(onnxBuilder, {pred, lhs, rhs});
    pred = newValues[0];
    lhs = newValues[1];
    rhs = newValues[2];

    tosa::replaceOpWithNewOpPreservingResultNames<mlir::tosa::SelectOp>(
        rewriter, op, op.getType(), pred, lhs, rhs);
    return success();
  }
};

} // namespace

void populateLoweringONNXWhereOpToTOSAPattern(ConversionTarget & /*target*/,
    RewritePatternSet &patterns, TypeConverter &typeConverter,
    MLIRContext *ctx) {
  patterns.insert<ONNXWhereLoweringToTOSA>(typeConverter, ctx);
}
} // namespace onnx_mlir
