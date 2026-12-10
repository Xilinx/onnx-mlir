// (c) Copyright 2022 - 2025 Advanced Micro Devices, Inc. All Rights reserved.

#include <memory>
#include <variant>

#include <llvm/ADT/STLExtras.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Quant/IR/Quant.h>
#include <mlir/Dialect/Quant/IR/QuantTypes.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/IR/Value.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include "ResultNamesUpdater.hpp"
#include "onnx/onnx_pb.h"
#include "src/Dialect/ONNX/ONNXOps.hpp"

using namespace mlir;

namespace onnx_mlir {

/* NOTE:
 * This conversion pass does not touch types where Q/DQ's are missing.
 * There is no insertion of "fake" quantization nodes.
 * This may create ops taking quantized operands and producing fp32 results
 * or vice-versa
 */

namespace {
template <typename QDQOp>
std::variant<quant::QuantizedType, StringLiteral> getQuantType(QDQOp op) {
  if constexpr (std::is_same_v<QDQOp, ONNXQuantizeLinearOp>) {
    if (op.getPrecision() != onnx::TensorProto::UNDEFINED)
      return StringLiteral("Explicit quantization precision is not supported");
  } else {
    if (op.getOutputDtype() != onnx::TensorProto::UNDEFINED &&
        getElementTypeOrSelf(op.getXScale()) != getElementTypeOrSelf(op.getY()))
      return StringLiteral("Mixed dequantization precision is not supported");
  }

  auto scaleOp = op->getOperand(1).template getDefiningOp<ONNXConstantOp>();
  auto zeropointOp = op->getOperand(2).template getDefiningOp<ONNXConstantOp>();
  if (!scaleOp || !zeropointOp)
    return StringLiteral("Scale/Zeropoint not constant");

  auto scale =
      dyn_cast_if_present<DenseIntOrFPElementsAttr>(scaleOp.getValueAttr());
  auto zeropoint =
      dyn_cast_if_present<DenseIntOrFPElementsAttr>(zeropointOp.getValueAttr());
  if (!scale || !zeropoint)
    return StringLiteral("Scale/Zeropoint not DenseElementsAttr");
  if (!isa<FloatType>(scale.getElementType()) ||
      isa<Float8E8M0FNUType>(scale.getElementType()) ||
      !isa<IntegerType>(zeropoint.getElementType()))
    return StringLiteral("Scale or zero-point element type not supported");

  Value input = op->getOperand(0);
  Value result = op->getResult(0);

  Type storageType;
  Type expressedType;
  if constexpr (std::is_same_v<QDQOp, ONNXDequantizeLinearOp>) {
    storageType = cast<TensorType>(input.getType()).getElementType();
    expressedType = cast<TensorType>(result.getType()).getElementType();
  } else if constexpr (std::is_same_v<QDQOp, ONNXQuantizeLinearOp>) {
    storageType = cast<TensorType>(result.getType()).getElementType();
    expressedType = cast<TensorType>(input.getType()).getElementType();
  } else {
    // Cannot directly use static_assert(false) before c++23
    // Creating a templated lambda and invoking immediately
    []<bool flag = false>() {
      static_assert(flag, "Only defined for DequantizeLinear & QuantizeLinear");
    }();
  }

  if (auto qType = dyn_cast<quant::QuantizedType>(expressedType))
    return qType;

  // UniformQuantized(PerAxis)Type only supports integer storage. FP8 / other
  // float-typed "quantized" tensors (e.g. Float8E4M3FN) cannot be modeled
  // here and reading their zero-point as APInt would assert, so skip them.
  if (!mlir::isa<mlir::IntegerType>(storageType))
    return StringLiteral(
        "Non-integer (e.g. float8) quantized storage not supported");

  bool isSigned =
      storageType.isSignedInteger() || storageType.isSignlessInteger();

  if (scale.getNumElements() == 1 && zeropoint.getNumElements() == 1) {
    return quant::UniformQuantizedType::get(isSigned, storageType,
        expressedType,
        scale.template getSplatValue<APFloat>().convertToDouble(),
        isSigned ? zeropoint.template getSplatValue<APInt>().getSExtValue()
                 : zeropoint.template getSplatValue<APInt>().getZExtValue(),
        quant::QuantizedType::getDefaultMinimumForInteger(
            isSigned, storageType.getIntOrFloatBitWidth()),
        quant::QuantizedType::getDefaultMaximumForInteger(
            isSigned, storageType.getIntOrFloatBitWidth()));
  } else if (op.getBlockSize() == 0) {
    SmallVector<double> scales(scale.getNumElements());
    llvm::transform(scale.template getValues<APFloat>(), scales.begin(),
        [](APFloat apFloat) { return apFloat.convertToDouble(); });
    SmallVector<int64_t> zeropoints(zeropoint.getNumElements());
    llvm::transform(zeropoint.template getValues<APInt>(), zeropoints.begin(),
        [isSigned](APInt apInt) {
          return isSigned ? apInt.getSExtValue() : apInt.getZExtValue();
        });
    return quant::UniformQuantizedPerAxisType::get(isSigned, storageType,
        expressedType, scales, zeropoints, op.getAxis(),
        quant::QuantizedType::getDefaultMinimumForInteger(
            isSigned, storageType.getIntOrFloatBitWidth()),
        quant::QuantizedType::getDefaultMaximumForInteger(
            isSigned, storageType.getIntOrFloatBitWidth()));
  }

  // TODO: Add support for blockwise quantization
  return StringLiteral("Blockwise quantization not supported");
}

} // namespace

class DQToSCast : public OpRewritePattern<ONNXDequantizeLinearOp> {
public:
  using OpRewritePattern<ONNXDequantizeLinearOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXDequantizeLinearOp dqOp, PatternRewriter &rewriter) const override {
    bool hasTermUser = llvm::any_of(dqOp.getY().getUsers(),
        [](Operation *op) { return op->hasTrait<OpTrait::IsTerminator>(); });
    bool hasNonTermUser = llvm::any_of(dqOp.getY().getUsers(),
        [](Operation *op) { return !op->hasTrait<OpTrait::IsTerminator>(); });

    // If only terminators use this DQ, keep it as float for the return.
    if (hasTermUser && !hasNonTermUser)
      return rewriter.notifyMatchFailure(
          dqOp, "Cannot convert DQ output to function return");

    auto qTypeErr = getQuantType(dqOp);
    if (std::holds_alternative<StringLiteral>(qTypeErr))
      return rewriter.notifyMatchFailure(
          dqOp, std::get<StringLiteral>(qTypeErr));

    // If both terminator and non-terminator users exist, split: clone the
    // DQ for the return branch so the original can be converted to scast
    // for internal (non-terminator) users that should stay quantized.
    if (hasTermUser && hasNonTermUser) {
      auto *clonedDQ = rewriter.clone(*dqOp);
      for (auto &use : llvm::make_early_inc_range(dqOp.getY().getUses()))
        if (use.getOwner()->hasTrait<OpTrait::IsTerminator>())
          use.set(clonedDQ->getResult(0));
    }

    auto qType = std::get<quant::QuantizedType>(qTypeErr);
    auto qTensorType = cast<TensorType>(dqOp.getType()).clone(qType);

    // Constants handling
    if (auto constOp = dqOp.getX().getDefiningOp<ONNXConstantOp>()) {
      Operation *dqRepl = nullptr;

      // Single-use constants are directly replaced in place of DQ
      if (constOp->hasOneUse())
        dqRepl = constOp;

      // Multi-use constants are duplicated (only if they are small)
      else if (auto constVal = dyn_cast_if_present<DenseElementsAttr>(
                   constOp.getValueAttr());
          constVal && (constVal.isSplat() || constVal.getRawData().size() < 32))
        dqRepl = rewriter.clone(*constOp);

      if (dqRepl) {
        // Update the result type to be quantized type
        rewriter.modifyOpInPlace(
            dqRepl, [&]() { dqRepl->getResult(0).setType(qTensorType); });
        rewriter.replaceOp(dqOp, dqRepl);
        return success();
      }
    }

    auto scast = quant::StorageCastOp::create(
        rewriter, dqOp.getLoc(), qTensorType, dqOp.getX());
    rewriter.replaceOp(dqOp, scast);
    return success();
  }
};

class QToSCast : public OpRewritePattern<ONNXQuantizeLinearOp> {
public:
  using OpRewritePattern<ONNXQuantizeLinearOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXQuantizeLinearOp qOp, PatternRewriter &rewriter) const override {
    if (isa<BlockArgument>(qOp.getOperand(0))) {
      return rewriter.notifyMatchFailure(
          qOp, "Cannot convert Q input from BlockArg");
    }

    if (!qOp.getOperand(0).hasOneUse()) {
      return rewriter.notifyMatchFailure(
          qOp, "Cannot convert Q whose operand has multiple uses");
    }

    auto qTypeErr = getQuantType(qOp);
    if (std::holds_alternative<StringLiteral>(qTypeErr))
      return rewriter.notifyMatchFailure(
          qOp, std::get<StringLiteral>(qTypeErr));

    auto qType = std::get<quant::QuantizedType>(qTypeErr);
    auto qTensorType = cast<TensorType>(qOp.getType()).clone(qType);
    rewriter.modifyOpInPlace(qOp, [&]() { qOp.getX().setType(qTensorType); });

    // Copy the ResultName of qOp to parentOp
    ResultNamesUpdater().notifyOperationReplaced(qOp, qOp.getX());

    auto scast = quant::StorageCastOp::create(
        rewriter, qOp.getLoc(), qOp.getY().getType(), qOp.getX());
    rewriter.replaceOp(qOp, scast);
    return success();
  }
};

class QuantTypesPass
    : public PassWrapper<QuantTypesPass, OperationPass<func::FuncOp>> {
  [[nodiscard]] StringRef getArgument() const override { return "quant-types"; }

  void getDependentDialects(::DialectRegistry &registry) const override {
    registry.insert<quant::QuantDialect>();
  }

  void runOnOperation() override {
    auto func = getOperation();
    auto *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<DQToSCast, QToSCast>(ctx);
    if (failed(applyPatternsGreedily(func, std::move(patterns))))
      signalPassFailure();
  }
};

std::unique_ptr<Pass> createQuantTypesPass() {
  return std::make_unique<QuantTypesPass>();
}

} // namespace onnx_mlir
