/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/Transforms/DeferredFoldable.hpp"
#include "src/Dialect/ONNX/Transforms/ResultNamesUpdater.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace onnx_mlir;

namespace {

class ReplaceIdentity : public RewritePattern {
public:
  ReplaceIdentity(MLIRContext *context, bool operationReplacement)
      : RewritePattern("onnx.Identity", 1, context),
        operationReplacement(operationReplacement) {}

  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &rewriter) const override {
    OperationState state(op->getLoc(), "onnx.Transpose");
    state.addOperands(op->getOperands());
    state.addTypes(op->getResultTypes());
    state.addAttribute("perm", rewriter.getI64ArrayAttr({0}));
    Operation *replacement = rewriter.create(state);
    rewriter.modifyOpInPlace(replacement,
        [&] { replacement->setAttr("rewritten", rewriter.getUnitAttr()); });
    if (operationReplacement) {
      rewriter.replaceAllOpUsesWith(op, replacement);
      rewriter.eraseOp(op);
    } else {
      rewriter.replaceOp(op, replacement->getResults());
    }
    return success();
  }

private:
  bool operationReplacement;
};

struct Listener : RewriterBase::Listener {
  unsigned inserted = 0, erased = 0, modified = 0, replaced = 0;
  bool namesVisible = true;

  void notifyOperationInserted(Operation *, OpBuilder::InsertPoint) override {
    ++inserted;
  }
  void notifyOperationErased(Operation *) override { ++erased; }
  void notifyOperationModified(Operation *) override { ++modified; }
  void notifyOperationReplaced(Operation *, ValueRange replacement) override {
    ++replaced;
    namesVisible &= replacement.size() == 1 &&
                    TensorName(replacement.front()).getNameStr() == "logical";
  }
};

OwningOpRef<ModuleOp> parse(MLIRContext &context, bool twoResults) {
  return parseSourceString<ModuleOp>(twoResults ? R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
        %first = "onnx.Identity"(%input) {ResultNames = ["logical"]} : (tensor<2xf32>) -> tensor<2xf32>
        %other = "onnx.Identity"(%input) {ResultNames = ["other"]} : (tensor<2xf32>) -> tensor<2xf32>
        return %first, %other : tensor<2xf32>, tensor<2xf32>
      }
    }
  )mlir"
                                                : R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> tensor<2xf32> {
        %first = "onnx.Identity"(%input) {ResultNames = ["logical"]} : (tensor<2xf32>) -> tensor<2xf32>
        return %first : tensor<2xf32>
      }
    }
  )mlir",
      &context);
}

int testScopeAndListener(MLIRContext &context, bool region) {
  auto module = parse(context, false);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceIdentity>(&context, region);
  FrozenRewritePatternSet frozen(std::move(patterns));
  Listener listener;
  GreedyRewriteConfig config;
  config.enableFolding(false).enableConstantCSE(false).setListener(&listener);
  bool changed = false;
  LogicalResult result =
      region ? applyPatternsGreedilyWithResultNames(
                   function.getBody(), frozen, config, &changed)
             : applyPatternsGreedilyWithResultNames(
                   function.getOperation(), frozen, config, &changed);
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  return failed(result) || !changed || config.getListener() != &listener ||
         listener.replaced != 1 || listener.inserted != 1 ||
         listener.erased != 1 || !listener.modified || !listener.namesVisible ||
         ret.getOperand(0).getDefiningOp()->getName().getStringRef() !=
             "onnx.Transpose" ||
         TensorName(ret.getOperand(0)).getNameStr() != "logical" ||
         failed(verify(*module));
}

int testDeferredAwareListener(MLIRContext &context, bool formAfterRewrites) {
  auto module = parse(context, false);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceIdentity>(&context, /*operationReplacement=*/false);
  FrozenRewritePatternSet frozen(std::move(patterns));
  Listener listener;
  GreedyRewriteConfig config;
  config.enableFolding(false).enableConstantCSE(false).setListener(&listener);
  FailureOr<bool> result =
      formAfterRewrites
          ? applyPatternsThenFormDeferredExpressions(function, frozen, config)
          : FailureOr<bool>(succeeded(applyPatternsOutsideDeferredFoldable(
                function, frozen, config)));
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  return failed(result) || !*result || listener.replaced != 1 ||
         !listener.namesVisible ||
         TensorName(ret.getOperand(0)).getNameStr() != "logical" ||
         failed(verify(*module));
}

int testConfigAndChanged(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> tensor<2xf32> {
        %first = "builtin.unrealized_conversion_cast"(%input) {ResultNames = ["logical"]} : (tensor<2xf32>) -> tensor<2xf32>
        return %first : tensor<2xf32>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  FrozenRewritePatternSet empty{RewritePatternSet(&context)};
  GreedyRewriteConfig config;
  config.enableFolding(false);
  bool changed = true;
  auto disabledResult = applyPatternsGreedilyWithResultNames(
      function.getOperation(), empty, config, &changed);
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  if (failed(disabledResult) || changed ||
      !ret.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>()) {
    llvm::errs() << "config_changed disabled: driver_failed="
                 << failed(disabledResult) << " changed=" << changed << "\n";
    return 1;
  }
  config.enableFolding(true);
  auto firstResult = applyPatternsGreedilyWithResultNames(
      function.getOperation(), empty, config, &changed);
  if (failed(firstResult) || !changed) {
    llvm::errs() << "config_changed first: driver_failed="
                 << failed(firstResult) << " changed=" << changed << "\n";
    return 1;
  }
  if (ret.getOperand(0) != function.getArgument(0)) {
    llvm::errs() << "config_changed first: result_is_argument=false\n";
    return 1;
  }
  changed = true;
  return failed(applyPatternsGreedilyWithResultNames(
             function.getBody(), empty, config, &changed)) ||
         changed || failed(verify(*module));
}

int testSelectedOperations(MLIRContext &context) {
  auto module = parse(context, true);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  Operation *selected = ret.getOperand(0).getDefiningOp();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceIdentity>(&context, false);
  FrozenRewritePatternSet frozen(std::move(patterns));
  Listener listener;
  GreedyRewriteConfig config;
  config.setStrictness(GreedyRewriteStrictness::ExistingOps)
      .enableFolding(false)
      .enableConstantCSE(false)
      .setListener(&listener);
  bool changed = false, allErased = false;
  auto result = applyOpPatternsGreedilyWithResultNames(
      ArrayRef<Operation *>(selected), frozen, config, &changed, &allErased);
  return failed(result) || !changed || !allErased || listener.replaced != 1 ||
         listener.inserted != 1 || listener.erased != 1 ||
         !listener.namesVisible ||
         ret.getOperand(0).getDefiningOp()->getName().getStringRef() !=
             "onnx.Transpose" ||
         ret.getOperand(1).getDefiningOp()->getName().getStringRef() !=
             "onnx.Identity" ||
         TensorName(ret.getOperand(1)).getNameStr() != "other" ||
         failed(verify(*module));
}

int testShortResultNames(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
        %dest:2 = "builtin.unrealized_conversion_cast"(%input) {ResultNames = ["existing"]} : (tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)
        %other = "onnx.Identity"(%input) {ResultNames = ["other"]} : (tensor<2xf32>) -> tensor<2xf32>
        %source:2 = "builtin.unrealized_conversion_cast"(%input) {ResultNames = ["transferred"]} : (tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>)
        return %source#0, %source#1 : tensor<2xf32>, tensor<2xf32>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;

  auto function = *module->getOps<func::FuncOp>().begin();
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  auto dest = cast<UnrealizedConversionCastOp>(function.front().front());
  Value other = dest->getNextNode()->getResult(0);
  SmallVector<Value> replacements{dest.getResult(1), other};

  ResultNamesUpdater updater;
  updater.notifyOperationReplaced(
      ret.getOperand(0).getDefiningOp(), ValueRange(replacements));
  return TensorName(dest.getResult(0)).getNameStr() != "existing" ||
         TensorName(dest.getResult(1)).getNameStr() != "transferred" ||
         TensorName(other).getNameStr() != "other";
}

} // namespace

int main() {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, ONNXDialect>();
  int failures =
      testScopeAndListener(context, false) +
      testScopeAndListener(context, true) + testConfigAndChanged(context) +
      testSelectedOperations(context) + testShortResultNames(context) +
      testDeferredAwareListener(context, false) +
      testDeferredAwareListener(context, true);
  if (failures)
    llvm::errs() << failures << " greedy rewrite driver checks failed\n";
  return failures;
}
